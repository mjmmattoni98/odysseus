# src/research_handler.py
"""Handler for research service integration with expandable UI support.

Uses the IterResearch-style DeepResearcher (LLM-in-the-loop) as the primary
engine, falling back to the legacy ResearchOrchestrator or basic web search
if needed.

Includes a task registry so research survives page refreshes and can be cancelled.
"""
import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Optional, Dict

from src.research_utils import strip_thinking, is_low_quality
from src.research_sources import (
    SourceRules, effective_source_rules, finding_allowed, usable_findings, verify_citations,
)
from src.constants import DEEP_RESEARCH_DIR

logger = logging.getLogger(__name__)

RESEARCH_DATA_DIR = Path(DEEP_RESEARCH_DIR)
_RESEARCH_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9-]{1,128}$")
_SEARCH_CONTINUATIONS = {
    "search",
    "search this",
    "can you search",
    "can you search this",
    "please search",
    "look it up",
    "look this up",
    "web search",
    "use web",
    "search online",
}


def _bounded_int(value, *, default: int, minimum: int, maximum: int) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, n))


def run_time_limit() -> Optional[int]:
    """Seconds a whole run may take ("Max time" in Settings), None for no limit."""
    from src.settings import get_setting
    try:
        seconds = int(get_setting("research_run_timeout_seconds", 1800))
    except (TypeError, ValueError):
        seconds = 1800
    return None if seconds <= 0 else _bounded_int(seconds, default=1800, minimum=60, maximum=86400)


def search_time_limit(endpoint: str, run_limit: Optional[int]) -> int:
    """Seconds after which a run starts no further search round.

    Five minutes keep a paid model from searching on and on. A self-hosted one
    can need them for its plan alone, so it may search for three quarters of the
    run and has the rest for the report.
    """
    from src.model_context import is_local_endpoint
    if not is_local_endpoint(endpoint):
        return 300
    return 1800 if run_limit is None else run_limit * 3 // 4


def _format_probe_failure(model: str, exc: Exception) -> str:
    """Turn a failed research model probe into a user-facing message."""
    detail = getattr(exc, "detail", None)
    status = getattr(exc, "status_code", None)
    err = str(detail if detail is not None else exc).strip()

    if status in {401, 403} or "401" in err or "API key" in err or "Unauthorized" in err:
        return f"Model '{model}' requires an API key. Check your endpoint configuration."

    if status and err:
        return f"Model '{model}' probe failed: {err}"

    if err:
        return f"Cannot reach model '{model}' — {err}"

    return f"Cannot reach model '{model}' — check that the endpoint is running and accessible."


def _research_json_path(session_id: str) -> Optional[Path]:
    if not isinstance(session_id, str) or not _RESEARCH_SESSION_ID_RE.fullmatch(session_id):
        return None
    root = RESEARCH_DATA_DIR.resolve()
    path = (RESEARCH_DATA_DIR / f"{session_id}.json").resolve()
    try:
        path.relative_to(root)
    except ValueError:
        return None
    return path


class ResearchHandler:
    """Handles research service operations with iterative deep research."""

    def __init__(self):
        self._legacy_engine = None
        self._active_tasks: Dict[str, dict] = {}
        self._owned_tasks: set[asyncio.Task] = set()
        self._shutdown = False
        self._initialize_legacy_engine()
        RESEARCH_DATA_DIR.mkdir(parents=True, exist_ok=True)

    def _initialize_legacy_engine(self):
        """Initialize the legacy research engine as a fallback."""
        try:
            from research_engine import ResearchOrchestrator, Config
            config = Config(max_searches=12, max_content_per_page=15000)
            self._legacy_engine = ResearchOrchestrator(config)
            logger.info("Legacy ResearchOrchestrator initialized (fallback)")
        except ImportError:
            logger.info("Legacy research_engine.py not found — DeepResearcher only")
            self._legacy_engine = None
        except Exception as e:
            logger.warning(f"Legacy research engine init failed: {e}")
            self._legacy_engine = None

    # ------------------------------------------------------------------
    # Query synthesis & planning
    # ------------------------------------------------------------------

    async def synthesize_query(
        self, sess, latest_message: str,
        llm_endpoint: str, llm_model: str, llm_headers: dict = None,
    ) -> str:
        """Synthesize the conversation into a single focused research query.

        Reads the session history and latest message to produce a clear,
        specific research question that captures the user's full intent.
        Falls back to the latest message if synthesis fails.
        """
        # Build conversation context from history
        history = getattr(sess, 'history', [])

        # A bare affirmation ("yes", "ok", "go ahead") is the user accepting the
        # clarifying-question round, NOT a research topic — researching the word
        # "yes" is the classic failure here. When synthesis can't run or fails,
        # fall back to the earliest substantive user message (the original ask)
        # rather than the literal follow-up.
        #
        # Match on an explicit affirmation/continuation phrase only (plus the
        # empty/punctuation-only case). We deliberately do NOT use a length
        # heuristic: a short answer like "UK", "C++", or "Rust" is a real topic
        # in a clarification flow and must be left untouched.
        _AFFIRMATIONS = {
            "yes", "y", "yeah", "yep", "yup", "sure", "sure thing", "ok", "okay",
            "k", "kk", "go", "go ahead", "go for it", "do it", "please",
            "yes please", "sounds good", "continue", "proceed", "lets go",
            "let's go", "yes go ahead",
        }

        def _normalize(text: str) -> str:
            return (text or "").strip().lower().strip("!.? ")

        def _is_continuation(text: str) -> bool:
            normalized = re.sub(r"\s+", " ", _normalize(text))
            return normalized in _AFFIRMATIONS or normalized in _SEARCH_CONTINUATIONS

        def _fallback() -> str:
            normalized = _normalize(latest_message)
            if normalized and not _is_continuation(latest_message):
                return latest_message  # short or long, it's a real topic
            # Affirmation, or empty/punctuation-only: use the original ask.
            for m in history:
                c = (m.content or "").strip()
                if m.role == "user" and c and not _is_continuation(c):
                    return c
            return latest_message

        if len(history) <= 1:
            return _fallback()  # No conversation to synthesize

        # Take last 6 messages max for context
        recent = history[-6:]
        convo = "\n".join(
            f"{'User' if m.role == 'user' else 'Assistant'}: {m.content[:500]}"
            for m in recent if m.content
        )
        convo += f"\nUser: {latest_message}"

        try:
            from src.llm_core import llm_call_async

            response = await llm_call_async(
                url=llm_endpoint,
                model=llm_model,
                messages=[{"role": "user", "content":
                    "Read this conversation and write a single, specific research query that captures "
                    "what the user wants to know. Include all relevant context, constraints, and preferences "
                    "they mentioned. Output ONLY the research query — nothing else.\n\n"
                    f"Conversation:\n{convo}"
                }],
                temperature=0.1,
                max_tokens=200,
                headers=llm_headers,
                timeout=15,
                max_retries=1,
            )
            query = strip_thinking(response).strip().strip('"\'')
            if query and len(query) > 5:
                return query
        except Exception as e:
            logger.warning(f"Query synthesis failed: {e}")

        return _fallback()

    async def generate_plan(
        self, query: str, llm_endpoint: str, llm_model: str, llm_headers: dict = None,
    ) -> Optional[dict]:
        """Generate a research plan for user review before starting research."""
        try:
            from src.deep_research import RESEARCH_PLAN_PROMPT, RESEARCH_PLAN_SCHEMA, current_date_context
            from src.llm_core import llm_call_async

            prompt = current_date_context() + RESEARCH_PLAN_PROMPT.format(question=query)
            response = await llm_call_async(
                url=llm_endpoint,
                model=llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=1024,
                headers=llm_headers,
                timeout=30,
                max_retries=1,
                response_schema=RESEARCH_PLAN_SCHEMA,
            )
            response = strip_thinking(response)

            # Try to parse structured plan
            import json as _json
            parsed = None
            try:
                # Try to extract JSON from response
                _clean = response.strip()
                if _clean.startswith("```"):
                    _clean = re.sub(r'^```(?:json)?\s*', '', _clean)
                    _clean = re.sub(r'\s*```$', '', _clean)
                import re as _re
                _match = _re.search(r'\{[\s\S]*\}', _clean)
                if _match:
                    parsed = _json.loads(_match.group())
            except Exception:
                pass

            return {
                "sub_questions": parsed.get("sub_questions", []) if parsed else [],
                "key_topics": parsed.get("key_topics", []) if parsed else [],
                "success_criteria": parsed.get("success_criteria", "") if parsed else "",
                "raw": response,
            }
        except Exception as e:
            logger.warning(f"Research plan generation failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Task registry — background research with persistence
    # ------------------------------------------------------------------

    def rename_owner(self, old_owner: str, new_owner: str) -> int:
        """Move in-flight research tasks from one owner key to another."""
        old_key = str(old_owner or "").strip().lower()
        new_key = str(new_owner or "").strip().lower()
        if not old_key or not new_key:
            return 0

        changed = 0
        for entry in list(self._active_tasks.values()):
            if not isinstance(entry, dict):
                continue
            if str(entry.get("owner", "")).strip().lower() == old_key:
                entry["owner"] = new_key
                changed += 1
        return changed

    def start_research(
        self,
        session_id: str,
        query: str,
        llm_endpoint: str,
        llm_model: str,
        max_time: int = None,
        hard_timeout: int = None,
        llm_headers: dict = None,
        on_complete: callable = None,
        prior_report: str = "",
        prior_findings: list = None,
        prior_urls: set = None,
        max_rounds: int = 0,
        search_provider: str = None,
        category: str = None,
        extraction_timeout: int = None,
        extraction_concurrency: int = None,
        owner: str = "",
        report_length: str = None,
        source_rules: dict = None,
        run_settings: dict = None,
        previous_version: dict = None,
        fresh_fetch: bool = False,
    ) -> dict:
        """Start research as a background task. Returns task info dict.

        max_rounds=0 is Auto: the research preset caps the run and the AI's
        _should_stop decision (after the preset's small minimum) ends it
        earlier. An explicit count means roughly that many rounds.

        ``report_length`` (auto/brief/standard/detailed) and ``source_rules``
        are combined with any length or source restriction in ``query``.
        ``run_settings`` is persisted so the research can be refreshed with
        the same settings; ``previous_version`` (id, lineage_id, version,
        sources, raw_report) makes this run a refresh saved as a new version.
        ``fresh_fetch`` re-downloads pages instead of reusing the web-content
        cache; a refresh always does, so its change summary compares the
        pages as they are now.
        """
        if getattr(self, '_shutdown', False):
            raise RuntimeError("Research handler is shut down")
        if _research_json_path(session_id) is None:
            raise ValueError("Invalid research session_id")
        from src.research_presets import resolve_report_length
        rules = effective_source_rules(source_rules, query)
        length_plan = resolve_report_length(report_length, query)

        if hard_timeout is None:
            hard_timeout = run_time_limit()
        if max_time is None:
            max_time = search_time_limit(llm_endpoint, hard_timeout)

        # Cancel any existing research for this session
        if session_id in self._active_tasks:
            existing = self._active_tasks[session_id]
            if existing.get("status") == "running":
                self.cancel_research(session_id)

        entry = {
            "task": None,
            "researcher": None,
            "query": query,
            "status": "running",
            "progress": {},
            "result": None,
            "started_at": time.time(),
            "category": category,
            "mode": "research",
            # SECURITY: track ownership so all reads / saves can filter by user.
            "owner": owner or "",
            "source_rules": rules.to_dict(),
            "report_length": length_plan.to_dict(),
            "run_settings": dict(run_settings or {}),
            "previous_version": previous_version or None,
        }
        self._active_tasks[session_id] = entry
        seed_urls = None
        if previous_version:
            from src.research_versions import refresh_seed_urls
            seed_urls = refresh_seed_urls(previous_version, rules) or None
        fresh_fetch = bool(fresh_fetch or previous_version)

        def on_progress(event):
            entry["progress"] = event

        _completed = False

        def _guarded_complete(*args, **kwargs):
            nonlocal _completed
            if _completed:
                return
            _completed = True
            if on_complete:
                on_complete(*args, **kwargs)

        async def _run():
            # Hard wall-clock timeout — saves partial results if an LLM call hangs
            # hard_timeout passed from start_research()
            try:
                result = await asyncio.wait_for(
                    self.call_research_service(
                        query, llm_endpoint, llm_model,
                        max_time=max_time,
                        progress_callback=on_progress,
                        _task_entry=entry,
                        llm_headers=llm_headers,
                        prior_report=prior_report,
                        prior_findings=prior_findings,
                        prior_urls=prior_urls,
                        max_rounds=max_rounds,
                        search_provider=search_provider,
                        category=category,
                        session_id=session_id,
                        extraction_timeout=extraction_timeout,
                        extraction_concurrency=extraction_concurrency,
                        report_length=report_length,
                        source_rules=rules,
                        seed_urls=seed_urls,
                        fresh_fetch=fresh_fetch,
                    ),
                    timeout=hard_timeout,
                )
                if entry["status"] != "running":
                    return
                entry["result"] = result
                failure = self._failed_attempt(entry, previous_version)
                if failure:
                    # Same shape as other failed runs: in memory only, so the
                    # stream/status/chat delivery report an error and nothing
                    # reaches the library or the version history.
                    entry["result"] = failure
                    entry["status"] = "error"
                    on_progress({"phase": "error", "message": failure[:300]})
                    return
                if previous_version:
                    on_progress({"phase": "comparing", "message": "Comparing with the previous version..."})
                    await self._summarize_refresh(entry, llm_endpoint, llm_model, llm_headers)
                entry["status"] = "done"
                self._save_result(session_id, entry)
                # Persist to DB via callback (ensures result survives even if SSE disconnected)
                try:
                    sources = entry.get("sources", [])
                    researcher = entry.get("researcher")
                    findings = self._extract_raw_findings(researcher.findings) if researcher and researcher.findings else []
                    _guarded_complete(session_id, result, sources, findings)
                except Exception as cb_err:
                    logger.error(f"on_complete callback failed: {cb_err}")
            except asyncio.TimeoutError:
                if entry["status"] != "running":
                    return
                logger.error(f"Research hard timeout ({hard_timeout}s) for session {session_id}")
                entry["status"] = "error"
                # If we have partial results, save what we have
                researcher = entry.get("researcher")
                failure = (self._failed_attempt(entry, previous_version,
                                                f"Research timed out after {hard_timeout}s.")
                           if previous_version else "")
                if failure:
                    entry["result"] = failure
                elif researcher and researcher.evolving_report:
                    entry["result"] = self._format_research_report(
                        query, self._partial_report(researcher),
                        researcher.get_stats(), hard_timeout,
                    )
                    entry["status"] = "done"
                    self._save_result(session_id, entry)
                    try:
                        sources = self._extract_sources(researcher.findings, rules) if researcher.findings else []
                        findings = self._extract_raw_findings(researcher.findings) if researcher.findings else []
                        _guarded_complete(session_id, entry["result"], sources, findings)
                    except Exception as e:
                        logger.warning(f"on_complete callback failed in timeout branch: {e}")
                else:
                    entry["result"] = f"Research timed out after {hard_timeout}s. The model may be too slow for deep research."
                on_progress({"phase": "error", "message": f"Research timed out after {hard_timeout}s"})
            except asyncio.CancelledError:
                entry["status"] = "cancelled"
                raise
            except Exception as e:
                if entry["status"] != "running":
                    return
                logger.error(f"Background research failed: {e}", exc_info=True)
                # Preserve partial findings if available (mirrors timeout branch)
                researcher = entry.get("researcher")
                failure = (self._failed_attempt(entry, previous_version, f"Research failed: {e}.")
                           if previous_version else "")
                if failure:
                    entry["result"] = failure
                    entry["status"] = "error"
                elif researcher and researcher.evolving_report:
                    _elapsed = time.time() - entry["started_at"]
                    entry["result"] = self._format_research_report(
                        query, self._partial_report(researcher),
                        researcher.get_stats(), _elapsed,
                    )
                    entry["status"] = "done"
                    self._save_result(session_id, entry)
                    try:
                        sources = self._extract_sources(researcher.findings, rules) if researcher.findings else []
                        findings = self._extract_raw_findings(researcher.findings) if researcher.findings else []
                        _guarded_complete(session_id, entry["result"], sources, findings)
                    except Exception as cb_err:
                        logger.warning(f"on_complete callback failed in error branch: {cb_err}")
                    on_progress({"phase": "warning", "message": f"Research finished with errors — partial results saved ({_elapsed:.0f}s elapsed)"})
                else:
                    entry["result"] = str(e)
                    entry["status"] = "error"

        task = asyncio.create_task(_run())
        entry["task"] = task
        # A replacement removes its predecessor from _active_tasks while that
        # task may still be closing a provider. Retain cleanup ownership too.
        if not hasattr(self, '_owned_tasks'):
            self._owned_tasks = set()
        self._owned_tasks.add(task)
        task.add_done_callback(self._owned_tasks.discard)
        return {
            "session_id": session_id, "status": "running", "query": query,
            "source_rules": entry["source_rules"], "report_length": entry["report_length"],
        }

    @staticmethod
    def _partial_report(researcher) -> str:
        """The evolving report saved after a timeout or error, within the
        run's hard word limit like every other way a report is returned."""
        from src.research_presets import trim_report_to_words
        return trim_report_to_words(researcher.evolving_report,
                                    getattr(researcher, "report_word_limit", None))

    async def _summarize_refresh(self, entry: dict, llm_endpoint: str, llm_model: str,
                                 llm_headers: dict = None) -> None:
        """Attach a change summary comparing this refresh with its previous version."""
        from src.research_versions import build_change_summary, compare_sources, summarize_conclusion_changes
        previous = entry.get("previous_version") or {}
        try:
            researcher = entry.get("researcher")
            rules = SourceRules.from_dict(entry.get("source_rules"))
            current = self._extract_sources(getattr(researcher, "findings", None) or [], rules)
            note = await summarize_conclusion_changes(
                entry.get("query", ""),
                previous.get("raw_report") or "",
                entry.get("raw_report") or "",
                compare_sources(previous.get("sources") or [], current),
                llm_endpoint=llm_endpoint,
                llm_model=llm_model,
                llm_headers=llm_headers,
            )
            entry["change_summary"] = build_change_summary(previous, current, conclusion_summary=note)
        except Exception as e:
            logger.warning(f"Research refresh comparison failed: {e}")

    async def shutdown(self, timeout: float = 10) -> int:
        """Cancel active research and wait up to timeout seconds for cleanup.

        Returns the number of tasks still pending after the bounded wait.
        """
        self._shutdown = True
        tasks = set(getattr(self, '_owned_tasks', ()))
        for session_id, entry in list(self._active_tasks.items()):
            if entry.get("status") == "running":
                self.cancel_research(session_id)
            task = entry.get("task")
            if task is not None and not task.done():
                tasks.add(task)
        if not tasks:
            return 0
        _, pending = await asyncio.wait(tasks, timeout=max(0, timeout))
        return len(pending)

    def get_status(self, session_id: str) -> Optional[dict]:
        """Get current research status for a session."""
        if session_id in self._active_tasks:
            entry = self._active_tasks[session_id]
            result = {
                "status": entry["status"],
                "progress": entry["progress"],
                "query": entry["query"],
                "started_at": entry["started_at"],
                "category": (
                    getattr(entry.get("researcher"), "category", None)
                    or entry.get("category")
                    or ""
                ),
                "mode": entry.get("mode") or "research",
            }
            # avg_duration is a historical figure over completed reports on
            # disk; get_avg_duration() globs and JSON-parses the whole research
            # dir, so compute it at most once per active stream (memoized on the
            # entry) instead of on every ~1s SSE poll. The disk branch below
            # never used it, so it no longer pays that cost at all.
            if "_avg_duration" not in entry:
                entry["_avg_duration"] = self.get_avg_duration()
            avg = entry["_avg_duration"]
            if avg is not None:
                result["avg_duration"] = round(avg, 1)
            return result
        # Check disk for completed research (skip consumed results)
        path = _research_json_path(session_id)
        if path is None:
            return None
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("consumed"):
                    return None
                return {
                    "status": data.get("status", "done"),
                    "progress": {},
                    "query": data.get("query", ""),
                    "started_at": data.get("started_at", 0),
                    "category": data.get("category") or "",
                    "mode": data.get("mode") or "research",
                }
            except Exception:
                pass
        return None

    def get_category(self, session_id: str) -> str:
        """Return the requested or auto-resolved report format."""
        if session_id in self._active_tasks:
            entry = self._active_tasks[session_id]
            researcher = entry.get("researcher")
            return str(
                getattr(researcher, "category", None)
                or entry.get("category")
                or ""
            )
        data = self._get_session_json(session_id)
        return str(data.get("category") or "") if isinstance(data, dict) else ""

    def get_mode(self, session_id: str) -> str:
        """Return whether the task performs research or a model-only explanation."""
        if session_id in self._active_tasks:
            return str(self._active_tasks[session_id].get("mode") or "research")
        data = self._get_session_json(session_id)
        return str(data.get("mode") or "research") if isinstance(data, dict) else "research"

    def cancel_research(self, session_id: str) -> bool:
        """Cancel running research for a session."""
        if session_id not in self._active_tasks:
            return False
        entry = self._active_tasks[session_id]
        if entry["status"] != "running":
            return False
        researcher = entry.get("researcher")
        if researcher:
            researcher.cancel()
        task = entry.get("task")
        if task and not task.done():
            task.cancel()
        entry["status"] = "cancelled"
        return True

    def get_result(self, session_id: str) -> Optional[str]:
        """Get the completed research result."""
        if session_id in self._active_tasks:
            entry = self._active_tasks[session_id]
            if entry["status"] in ("done", "error", "cancelled"):
                return entry.get("result")
        # Check disk (skip consumed results)
        path = _research_json_path(session_id)
        if path is None:
            return None
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("consumed"):
                    return None
                return data.get("result")
            except Exception:
                pass
        return None

    def get_sources(self, session_id: str) -> Optional[list]:
        """Get deduplicated source list from research findings."""
        # Check in-memory first
        if session_id in self._active_tasks:
            entry = self._active_tasks[session_id]
            if entry.get("sources"):
                return entry["sources"]
            researcher = entry.get("researcher")
            if researcher and researcher.findings:
                return self._extract_sources(researcher.findings, SourceRules.from_dict(entry.get("source_rules")))
        # Check disk
        path = _research_json_path(session_id)
        if path is None:
            return None
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return data.get("sources")
            except Exception:
                pass
        return None

    def get_raw_findings(self, session_id: str) -> Optional[list]:
        """Get raw per-source findings for display."""
        if session_id in self._active_tasks:
            entry = self._active_tasks[session_id]
            researcher = entry.get("researcher")
            if researcher and researcher.findings:
                return self._extract_raw_findings(researcher.findings, SourceRules.from_dict(entry.get("source_rules")))
        # Check disk
        path = _research_json_path(session_id)
        if path is None:
            return None
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return data.get("raw_findings")
            except Exception as e:
                logger.warning(f"Failed to read raw findings for {session_id}: {e}")
        return None

    def get_analyzed_urls(self, session_id: str) -> Optional[list]:
        """Get all analyzed URLs, including pages that did not yield findings."""
        if session_id in self._active_tasks:
            researcher = self._active_tasks[session_id].get("researcher")
            if researcher:
                return list(getattr(researcher, "analyzed_urls", []) or [])
        data = self._get_session_json(session_id)
        if isinstance(data, dict):
            return data.get("analyzed_urls")
        return None

    def get_source_state(self, session_id: str) -> str:
        """Get compact source-quality/gap state for UI/debug display."""
        if session_id in self._active_tasks:
            researcher = self._active_tasks[session_id].get("researcher")
            if researcher:
                try:
                    return researcher._source_state_summary()
                except Exception:
                    return ""
        data = self._get_session_json(session_id)
        if isinstance(data, dict):
            return str(data.get("source_state") or "")
        return ""

    def get_source_coverage(self, session_id: str) -> dict:
        """Get machine-readable source coverage stats for UI/debug display."""
        if session_id in self._active_tasks:
            researcher = self._active_tasks[session_id].get("researcher")
            if researcher:
                try:
                    coverage = researcher._source_coverage()
                    return coverage if isinstance(coverage, dict) else {}
                except Exception:
                    return {}
        data = self._get_session_json(session_id)
        if isinstance(data, dict):
            coverage = data.get("source_coverage")
            return coverage if isinstance(coverage, dict) else {}
        return {}

    def get_navigation_trace(self, session_id: str) -> list:
        """Get bounded research navigation/tool observations for debugging."""
        if session_id in self._active_tasks:
            researcher = self._active_tasks[session_id].get("researcher")
            if researcher:
                trace = getattr(researcher, "navigation_trace", []) or []
                return list(trace) if isinstance(trace, list) else []
        data = self._get_session_json(session_id)
        if isinstance(data, dict):
            trace = data.get("navigation_trace")
            return trace if isinstance(trace, list) else []
        return []

    def get_action_trace(self, session_id: str) -> list:
        """Get bounded research planner actions for debugging."""
        if session_id in self._active_tasks:
            researcher = self._active_tasks[session_id].get("researcher")
            if researcher:
                trace = getattr(researcher, "action_trace", []) or []
                return list(trace) if isinstance(trace, list) else []
        data = self._get_session_json(session_id)
        if isinstance(data, dict):
            trace = data.get("action_trace")
            return trace if isinstance(trace, list) else []
        return []

    @staticmethod
    def _source_metadata(f: dict) -> dict:
        meta = {}
        for key in ("retrieval", "source_kind", "source_reason", "content_hash", "final_url"):
            value = f.get(key)
            if value:
                meta[key] = value
        try:
            score = int(f.get("source_score"))
            meta["source_score"] = score
        except (TypeError, ValueError):
            pass
        return meta

    @staticmethod
    def _extract_sources(findings: list, rules: Optional[SourceRules] = None) -> list:
        """Extract deduplicated [{url, title}] from findings, filtering low-quality
        ones and any that break the run's source rules."""
        sources = []
        for f in usable_findings(findings, rules if rules is not None and rules.active else None):
            url = f.get("url", "")
            entry = {"url": url, "title": f.get("title", "") or url}
            og_img = f.get("og_image", "")
            if og_img:
                entry["image"] = og_img
            entry.update(ResearchHandler._source_metadata(f))
            sources.append(entry)
        return sources

    @staticmethod
    def _extract_raw_findings(findings: list, rules: Optional[SourceRules] = None) -> list:
        """Extract [{url, title, summary}] for per-source findings display, filtering junk."""
        try:
            items = []
            for f in findings:
                if not isinstance(f, dict):
                    continue
                if rules is not None and rules.active and not finding_allowed(f, rules):
                    continue
                url = f.get("url", "")
                title = f.get("title", "") or "Untitled"
                summary = f.get("summary", "")
                evidence = f.get("evidence", "")
                content = summary if summary else (evidence[:2000] if evidence else "")
                if url and content and not is_low_quality(content):
                    item = {"url": url, "title": title, "summary": content}
                    item.update(ResearchHandler._source_metadata(f))
                    items.append(item)
            return items
        except Exception as e:
            logger.warning(f"Failed to extract raw findings: {e}")
            return []

    def get_avg_duration(self) -> Optional[float]:
        """Compute average research duration from completed results on disk."""
        durations = []
        try:
            for p in RESEARCH_DATA_DIR.glob("*.json"):
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    if data.get("status") == "done":
                        started = data.get("started_at", 0)
                        completed = data.get("completed_at", 0)
                        if started and completed and completed > started:
                            durations.append(completed - started)
                except Exception:
                    continue
        except Exception:
            pass
        if durations:
            return sum(durations) / len(durations)
        return None

    def clear_result(self, session_id: str):
        """Mark result as consumed so it won't be re-rendered on refresh.

        Keeps the JSON on disk so visual reports can be generated later.
        """
        self._active_tasks.pop(session_id, None)
        path = _research_json_path(session_id)
        if path is None:
            return
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                data["consumed"] = True
                path.write_text(json.dumps(data), encoding="utf-8")
            except Exception:
                pass

    def _save_result(self, session_id: str, entry: dict):
        """Persist completed research result to disk."""
        try:
            path = _research_json_path(session_id)
            if path is None:
                logger.error("Refusing to save research result for invalid session_id: %r", session_id)
                return
            # Extract and cache sources + raw findings
            sources = []
            raw_findings = []
            rules = SourceRules.from_dict(entry.get("source_rules"))
            researcher = entry.get("researcher")
            if researcher and researcher.findings:
                sources = self._extract_sources(researcher.findings, rules)
                raw_findings = self._extract_raw_findings(researcher.findings, rules)
            entry["sources"] = sources
            source_state = ""
            source_coverage = {}
            analyzed_urls = []
            navigation_trace = []
            action_trace = []
            if researcher:
                analyzed_urls = list(getattr(researcher, "analyzed_urls", []) or [])
                trace = getattr(researcher, "navigation_trace", []) or []
                navigation_trace = list(trace) if isinstance(trace, list) else []
                planned = getattr(researcher, "action_trace", []) or []
                action_trace = list(planned) if isinstance(planned, list) else []
                try:
                    source_state = researcher._source_state_summary()
                    coverage = researcher._source_coverage()
                    source_coverage = coverage if isinstance(coverage, dict) else {}
                except Exception:
                    source_state = ""
                    source_coverage = {}

            citation_warnings = self._citation_warnings(entry, sources, analyzed_urls, navigation_trace, rules)
            entry["citation_warnings"] = citation_warnings
            figure_warnings = list(getattr(researcher, "figure_warnings", None) or []) if researcher else []

            data = {
                "query": entry["query"],
                "status": entry["status"],
                "result": entry["result"],
                "raw_report": entry.get("raw_report", ""),
                "sources": sources,
                "raw_findings": raw_findings,
                "analyzed_urls": analyzed_urls,
                "source_state": source_state,
                "source_coverage": source_coverage,
                "navigation_trace": navigation_trace,
                "action_trace": action_trace,
                "stats": entry.get("stats"),
                "category": entry.get("category"),
                "mode": entry.get("mode") or "research",
                "started_at": entry["started_at"],
                "completed_at": time.time(),
                # SECURITY: stamp owner so route handlers can filter by user.
                "owner": entry.get("owner", ""),
                "settings": entry.get("run_settings") or {},
                "source_rules": entry.get("source_rules") or {},
                "report_length": entry.get("report_length") or {},
                "citation_warnings": citation_warnings,
                "figure_warnings": figure_warnings,
            }
            previous = entry.get("previous_version")
            if previous:
                from src.research_versions import build_change_summary
                # Timeout/error saves skip the LLM note but keep the
                # deterministic evidence diff. Like the citation check it is
                # a diagnostic: a failure must not stop the version saving.
                change_summary = entry.get("change_summary") or {}
                if not change_summary:
                    try:
                        change_summary = build_change_summary(previous, sources)
                    except Exception as e:
                        logger.warning(f"Research change summary failed for {session_id}: {e}")
                data.update(
                    lineage_id=previous.get("lineage_id") or previous.get("id"),
                    version=int(previous.get("next_version") or 2),
                    previous_version_id=previous.get("id"),
                    change_summary=change_summary,
                )
            path.write_text(json.dumps(data), encoding="utf-8")
            logger.info(f"Research result saved to {path}")
            try:
                from src.event_bus import fire_event
                fire_event("research_completed", entry.get("owner") or None)
            except Exception:
                logger.debug("research_completed event dispatch failed", exc_info=True)
        except Exception as e:
            logger.error(f"Failed to save research result: {e}")

    @staticmethod
    def _read_urls(sources: list) -> list:
        """URLs a report may cite as read: each source and where it redirected."""
        return [u for s in sources for u in (s.get("url"), s.get("final_url")) if u]

    @staticmethod
    def _citation_warnings(entry: dict, sources: list, analyzed_urls: list,
                           navigation_trace: list, rules: SourceRules) -> list:
        """Flag cited links that were not read into the report's sources.

        A diagnostic only: any failure here (for example a malformed link the
        model wrote) yields no warnings rather than blocking the save.
        """
        try:
            attempted = [str(u.get("url") or "") for u in analyzed_urls if isinstance(u, dict)]
            attempted += [str(t.get("url") or "") for t in navigation_trace if isinstance(t, dict)]
            return verify_citations(
                entry.get("raw_report") or entry.get("result") or "",
                read_urls=ResearchHandler._read_urls(sources),
                attempted_urls=attempted,
                rules=rules if rules.active else None,
            )
        except Exception as e:
            logger.warning(f"Citation check failed; saving the report without it: {e}")
            return []

    def _get_session_json(self, session_id: str) -> Optional[dict]:
        """Load the saved research JSON for a session, if it exists."""
        path = _research_json_path(session_id)
        if path is None:
            return None
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return None

    @staticmethod
    def _format_trace_value(value) -> str:
        text = re.sub(r"\s+", " ", str(value or "")).strip()
        return text.replace("`", "'")

    @staticmethod
    def _research_diagnostics_markdown(data: dict) -> str:
        """Collapsed debug section for visual research reports."""
        if not isinstance(data, dict):
            return ""
        action_trace = data.get("action_trace") if isinstance(data.get("action_trace"), list) else []
        navigation_trace = data.get("navigation_trace") if isinstance(data.get("navigation_trace"), list) else []
        source_state = str(data.get("source_state") or "").strip()
        if not action_trace and not navigation_trace and not source_state:
            return ""

        lines = [
            "",
            "---",
            "",
            '<details markdown="1">',
            "<summary>Research trace</summary>",
            "",
        ]
        if action_trace:
            lines.extend(["### Planned Actions", ""])
            for item in action_trace[-20:]:
                if not isinstance(item, dict):
                    continue
                round_label = f"Round {item.get('round')}" if item.get("round") else "Round"
                source = ResearchHandler._format_trace_value(item.get("source") or "planner")
                tool = ResearchHandler._format_trace_value(item.get("tool") or "tool")
                requested_by = ResearchHandler._format_trace_value(item.get("requested_by") or "")
                target = ResearchHandler._format_trace_value(item.get("query") or item.get("url") or "")
                if item.get("status") == "skipped":
                    reason = ResearchHandler._format_trace_value(item.get("reason") or "skipped")
                    lines.append(f"- **{round_label}** `{source}` skipped `{tool}` {target} — {reason}")
                else:
                    alias = f" via `{requested_by}`" if requested_by and requested_by != tool else ""
                    lines.append(f"- **{round_label}** `{source}` -> `{tool}`{alias} {target}")
            lines.append("")
        if navigation_trace:
            lines.extend(["### Navigation", ""])
            for item in navigation_trace[-20:]:
                if not isinstance(item, dict):
                    continue
                tool = ResearchHandler._format_trace_value(item.get("tool") or "tool")
                status = ResearchHandler._format_trace_value(item.get("status") or "unknown")
                target = ResearchHandler._format_trace_value(item.get("query") or item.get("title") or item.get("url") or "")
                meta = []
                if item.get("results") is not None:
                    meta.append(f"{item.get('results')} results")
                if item.get("source_kind"):
                    meta.append(ResearchHandler._format_trace_value(item.get("source_kind")))
                if item.get("source_score") is not None:
                    meta.append(f"{item.get('source_score')}/100")
                suffix = f" ({'; '.join(meta)})" if meta else ""
                lines.append(f"- `{tool}` {target} -> **{status}**{suffix}")
            lines.append("")
        if source_state:
            lines.extend(["### Source State", "", "```text", source_state[:2000], "```", ""])
        lines.append("</details>")
        return "\n".join(lines)

    def get_report_html(self, session_id: str) -> Optional[str]:
        """Generate the visual HTML report for a session (always fresh from JSON)."""
        json_path = _research_json_path(session_id)
        if json_path is None:
            return None
        if not json_path.exists():
            logger.warning(f"No JSON found for visual report: {json_path}")
            return None

        try:
            from src.visual_report import generate_visual_report
            from src.research_versions import lineage_id, list_versions

            data = json.loads(json_path.read_text(encoding="utf-8"))
            report_md = data.get("raw_report") or data.get("result", "")
            diagnostics = self._research_diagnostics_markdown(data)
            if diagnostics:
                report_md = f"{report_md.rstrip()}\n{diagnostics}"
            versions = list_versions(
                RESEARCH_DATA_DIR, lineage_id(session_id, data), data.get("owner", ""),
            )
            html_content = generate_visual_report(
                question=data.get("query", ""),
                report_markdown=report_md,
                sources=data.get("sources"),
                stats=data.get("stats"),
                category=data.get("category"),
                session_id=session_id,
                hidden_images=data.get("hidden_images") or [],
                citation_warnings=data.get("citation_warnings") or [],
                figure_warnings=data.get("figure_warnings") or [],
                source_rules=data.get("source_rules") or {},
                change_summary=data.get("change_summary") or {},
                versions=versions,
            )
            logger.info(f"Visual report generated for {session_id}")
            return html_content
        except Exception as e:
            logger.error(f"Failed to generate visual report: {e}")
            return None

    def hide_image(self, session_id: str, image_url: str) -> bool:
        """Add image_url to the persisted hidden_images list for a research."""
        path = _research_json_path(session_id)
        if path is None:
            return False
        if not path.exists():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            hidden = data.get("hidden_images") or []
            if image_url not in hidden:
                hidden.append(image_url)
                data["hidden_images"] = hidden
                path.write_text(json.dumps(data), encoding="utf-8")
                logger.info(f"Hid image {image_url[:80]} for research {session_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to hide image: {e}")
            return False

    def unhide_all_images(self, session_id: str) -> bool:
        """Clear the hidden_images list for a research."""
        path = _research_json_path(session_id)
        if path is None:
            return False
        if not path.exists():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            data["hidden_images"] = []
            path.write_text(json.dumps(data), encoding="utf-8")
            logger.info(f"Cleared hidden_images for research {session_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to unhide images: {e}")
            return False

    @staticmethod
    async def _probe_endpoint(endpoint: str, model: str, headers: dict = None):
        """Quick probe to verify the LLM endpoint/model responds before research."""
        from src.llm_core import llm_call_async
        try:
            logger.info(f"Probing {model} at {endpoint} (has_auth={bool(headers and 'Authorization' in (headers or {}))})")
            await llm_call_async(
                url=endpoint,
                model=model,
                messages=[{"role": "user", "content": "hi"}],
                temperature=0,
                max_tokens=5,
                headers=headers,
                timeout=15,
                max_retries=1,
            )
            logger.info(f"Endpoint probe OK: {model}")
        except Exception as e:
            logger.error(f"Probe failed for {model}: {e}")
            raise RuntimeError(_format_probe_failure(model, e)) from e

    @staticmethod
    async def _resolve_profile(llm_endpoint: str, llm_model: str, max_report_tokens: int):
        """Resolve the research preset off the event loop (it may probe the
        endpoint). Any failure degrades to Custom with an unknown window."""
        from src.research_presets import PRESETS, ResearchProfile, resolve_research_profile
        try:
            return await asyncio.to_thread(
                resolve_research_profile, llm_endpoint, llm_model,
                max_report_tokens=max_report_tokens,
            )
        except Exception as e:
            logger.warning(f"Research preset resolution failed: {e}")
            from dataclasses import replace
            preset = replace(PRESETS["custom"], synthesis_max_tokens=max_report_tokens,
                             report_max_tokens=max_report_tokens)
            return ResearchProfile("custom", preset, None, None, "preset resolution failed")

    async def call_research_service(
        self,
        query: str,
        llm_endpoint: str,
        llm_model: str,
        max_time: int = 300,
        progress_callback=None,
        _task_entry: dict = None,
        llm_headers: dict = None,
        prior_report: str = "",
        prior_findings: list = None,
        prior_urls: set = None,
        max_rounds: int = 0,
        search_provider: str = None,
        category: str = None,
        extraction_timeout: int = None,
        extraction_concurrency: int = None,
        session_id: str = "",
        report_length: str = None,
        source_rules=None,
        seed_urls: list = None,
        fresh_fetch: bool = False,
    ) -> str:
        """
        Run iterative deep research using the LLM-in-the-loop DeepResearcher.

        Args:
            query: Research question
            llm_endpoint: LLM endpoint URL for chat completions
            llm_model: Model name/ID
            max_time: Maximum research time in seconds (default 5 minutes)
            _task_entry: Internal - registry entry to store researcher ref
            prior_report: Previous report to continue from.
            prior_findings: Previous findings to build on.
            prior_urls: URLs already visited (won't re-fetch).
            max_rounds: Round count; 0 = Auto (preset cap + AI stop decision).
            report_length: auto/brief/standard/detailed; length wording in
                the query ("briefly", "in 200 words") is honored too.
            source_rules: allowed/excluded domains and official-only switch
                (dict or SourceRules), merged with restrictions in the query.
            seed_urls: pages to re-read in round 1 (refresh comparisons).
            fresh_fetch: re-download pages past the web-content cache.

        Returns:
            Formatted research report with expandable section and summary
        """
        if max_rounds < 0:
            raise ValueError("max_rounds must be 0 or greater")
        allowed_categories = {None, "product", "comparison", "howto", "factcheck"}
        if category not in allowed_categories:
            raise ValueError(f"Unsupported research category: {category}")

        is_continuation = bool(prior_report)
        logger.info(f"{'Continuing' if is_continuation else 'Starting'} IterResearch Deep Research")
        logger.info(f"Query: {query}")
        logger.info(f"LLM: {llm_endpoint} / {llm_model}")
        logger.info(f"Max time: {max_time}s")
        if is_continuation:
            logger.info(f"Prior: {len(prior_findings or [])} findings, {len(prior_urls or set())} URLs")

        # Probe the endpoint before committing to a long research run.
        if progress_callback:
            progress_callback({"phase": "probing", "model": llm_model})
        await self._probe_endpoint(llm_endpoint, llm_model, llm_headers)

        # Resolved before the engine runs so the failure fallback below can
        # honor them too (they are pure parsing and do not raise).
        from src.research_presets import apply_report_length, resolve_report_length, research_round_limits
        length_plan = resolve_report_length(report_length, query)
        rules = (source_rules if isinstance(source_rules, SourceRules)
                 else effective_source_rules(source_rules, query))

        try:
            from src.deep_research import DeepResearcher

            from src.settings import get_setting
            _max_report_tokens = int(get_setting("research_max_tokens", 16384))
            _extraction_timeout = _bounded_int(
                extraction_timeout if extraction_timeout is not None else get_setting("research_extraction_timeout_seconds", 90),
                default=90,
                minimum=15,
                maximum=3600,
            )
            _extraction_concurrency = _bounded_int(
                extraction_concurrency if extraction_concurrency is not None else get_setting("research_extraction_concurrency", 3),
                default=3,
                minimum=1,
                maximum=12,
            )
            _planning_timeout = _bounded_int(
                get_setting("research_planning_timeout_seconds", _extraction_timeout),
                default=_extraction_timeout,
                minimum=15,
                maximum=3600,
            )
            _query_timeout = _bounded_int(
                get_setting("research_query_timeout_seconds", _extraction_timeout),
                default=_extraction_timeout,
                minimum=15,
                maximum=3600,
            )

            profile = await self._resolve_profile(llm_endpoint, llm_model, _max_report_tokens)
            preset = apply_report_length(profile.preset, length_plan)
            if max_rounds == 20:
                _max_rounds, _min_rounds, _auto_rounds = 20, 2, True
            else:
                _max_rounds, _min_rounds, _auto_rounds = research_round_limits(max_rounds, preset)
            _preset_label = preset.label + (" (auto)" if profile.requested == "auto" else "")
            _length_label = length_plan.describe(preset.report_min_words)
            logger.info(
                f"Research preset: {_preset_label} — {profile.reason}; "
                f"rounds {_min_rounds}..{_max_rounds}{' (auto)' if _auto_rounds else ''}; "
                f"length {_length_label} ({length_plan.source})"
                + (f"; source rules: {rules.describe()}" if rules.active else "")
            )

            researcher = DeepResearcher(
                llm_endpoint=llm_endpoint,
                llm_model=llm_model,
                llm_headers=llm_headers,
                max_rounds=_max_rounds,
                min_rounds=_min_rounds,
                auto_rounds=_auto_rounds,
                max_time=max_time,
                max_urls_per_round=preset.urls_per_query,
                max_content_chars=preset.page_chars,
                max_report_tokens=preset.report_max_tokens,
                synthesis_max_tokens=preset.synthesis_max_tokens,
                synthesis_window=preset.synthesis_findings,
                queries_first_round=preset.queries_first_round,
                queries_per_round=preset.queries_per_round,
                extraction_max_tokens=preset.extraction_max_tokens,
                query_max_tokens=preset.query_max_tokens,
                report_min_words=preset.report_min_words,
                expand_below_words=preset.expand_below_words,
                mechanical_think=preset.mechanical_think,
                context_window=profile.context_window,
                preset_label=_preset_label,
                extraction_timeout=_extraction_timeout,
                planning_timeout=_planning_timeout,
                query_timeout=_query_timeout,
                extraction_concurrency=_extraction_concurrency,
                progress_callback=progress_callback,
                search_provider=search_provider,
                category=category,
                session_id=session_id,
                source_rules=rules if rules.active else None,
                report_length=length_plan.name,
                report_length_label=_length_label,
                report_word_limit=length_plan.word_limit,
                fresh_fetch=bool(fresh_fetch),
            )
            if _task_entry is not None:
                _task_entry["researcher"] = researcher
                _task_entry["source_rules"] = rules.to_dict()
                _task_entry["report_length"] = {**length_plan.to_dict(), "description": _length_label}

            start_time = time.time()
            research_kwargs = {"seed_urls": list(seed_urls)} if seed_urls else {}
            report = await researcher.research(
                query,
                prior_report=prior_report,
                prior_findings=prior_findings,
                prior_urls=prior_urls,
                **research_kwargs,
            )
            elapsed = time.time() - start_time

            stats = researcher.get_stats()
            logger.info("IterResearch completed successfully")
            for key, value in stats.items():
                logger.info(f"  {key}: {value}")

            # Store raw report and stats for visual report generation
            if _task_entry is not None:
                _task_entry["raw_report"] = strip_thinking(report)
                _task_entry["stats"] = stats
                # Auto classification happens inside DeepResearcher. Keep the
                # resolved format on the task so it survives every UI path.
                _task_entry["category"] = researcher.category or category

            return self._format_research_report(
                query, report, stats, elapsed,
                figure_warnings=getattr(researcher, "figure_warnings", None),
            )

        except Exception as e:
            logger.error(f"DeepResearcher failed: {e}", exc_info=True)
            gaps = self._fallback_gaps(rules, bool(fresh_fetch))
            if gaps and _task_entry is not None:
                # The fallback will refuse to run; a background run then ends
                # as an error (not a saved report) with a plain-text reason.
                _task_entry["failure"] = self._constrained_failure_message(str(e), gaps)
            return await self._fallback_research(
                query, llm_endpoint, llm_model, max_time, str(e),
                rules=rules, fresh_fetch=bool(fresh_fetch), word_limit=length_plan.word_limit,
            )

    async def _fallback_research(
        self, query: str, llm_endpoint: str, llm_model: str,
        max_time: int, primary_error: str, *,
        rules: Optional[SourceRules] = None, fresh_fetch: bool = False,
        word_limit: Optional[int] = None,
    ) -> str:
        """Fall back to legacy engine, then to basic web search.

        Neither fallback can apply source rules or re-read pages past the
        content cache, so a run that has rules or is a refresh fails closed
        with an explanation instead of returning unrestricted or stale
        results. Whatever is returned is cut to the run's word limit.
        """
        from src.research_presets import trim_report_to_words
        unenforceable = self._fallback_gaps(rules, fresh_fetch)
        if unenforceable:
            logger.warning("Skipping research fallback; it cannot apply: %s", "; ".join(unenforceable))
            return trim_report_to_words(
                self._constrained_failure_report(primary_error, unenforceable), word_limit)
        # Try legacy orchestrator
        if self._legacy_engine:
            try:
                import asyncio
                logger.info("Falling back to legacy ResearchOrchestrator...")
                loop = asyncio.get_running_loop()
                result = await loop.run_in_executor(
                    None, self._legacy_engine.start_research, query, max_time
                )
                stats = self._get_legacy_stats()
                elapsed = float(stats.get("Duration", "0").rstrip("s") or 0)
                return self._format_research_report(
                    query, trim_report_to_words(result, word_limit), stats, elapsed)
            except Exception as e:
                logger.error(f"Legacy engine also failed: {e}")

        # Fall back to basic web search
        return trim_report_to_words(self._handle_research_failure(query, primary_error), word_limit)

    @staticmethod
    def _fallback_gaps(rules: Optional[SourceRules], fresh_fetch: bool) -> list:
        """Run settings the legacy/basic-search fallbacks cannot apply."""
        gaps = []
        if rules is not None and rules.active:
            gaps.append(f"source rules ({rules.describe()})")
        if fresh_fetch:
            gaps.append("refresh, which must re-read pages instead of using cached copies")
        return gaps

    @staticmethod
    def _constrained_failure_message(error: str, unenforceable: list) -> str:
        """Plain-text reason a run failed instead of using the fallback."""
        return (
            f"Research failed: {error}. The basic web-search fallback was skipped because it "
            "cannot apply this run's " + " or ".join(unenforceable)
            + ", so no unrestricted results are shown. Fix the error or adjust those settings, "
            "then run the research again."
        )

    @classmethod
    def _constrained_failure_report(cls, error: str, unenforceable: list) -> str:
        """Failure note returned instead of a fallback that would ignore the run's settings."""
        return "## Research failed\n\n" + cls._constrained_failure_message(error, unenforceable)

    def _entry_sources(self, entry: dict) -> list:
        """The run's usable sources so far (rule-filtered), without saving."""
        findings = getattr(entry.get("researcher"), "findings", None) or []
        if not findings:
            return []
        return self._extract_sources(findings, SourceRules.from_dict(entry.get("source_rules")))

    def _failed_attempt(self, entry: dict, previous_version: Optional[dict], reason: str = "") -> str:
        """Why this run must end as an error instead of a saved report ("" when it is fine).

        A run whose fallback failed closed has no report. A refresh that read
        no sources is not a new version: saving it would replace the latest
        good version and its change summary would list every previous source
        as removed.
        """
        detail = str(entry.pop("failure", "") or "")
        if not detail and previous_version and not self._entry_sources(entry):
            outcome = re.sub(r"\s+", " ", str(entry.get("raw_report") or "").replace("**", "")).strip()
            detail = " ".join(part for part in (
                reason, "No sources could be read.", outcome[:300]) if part)
        if not detail:
            return ""
        if previous_version:
            from src.research_versions import version_number
            return (f"Refresh failed, so no new version was saved; version "
                    f"{version_number(previous_version)} is unchanged. {detail}")
        return detail

    def _get_legacy_stats(self) -> dict:
        """Get statistics from the legacy research engine."""
        if not self._legacy_engine:
            return {}
        try:
            tracker = self._legacy_engine.progress_tracker
            return {
                "Findings": len(self._legacy_engine.findings),
                "Sources": len(self._legacy_engine.source_reports),
                "Searches": tracker.counters['searches_executed'],
                "URLs": tracker.counters['urls_processed'],
            }
        except Exception:
            return {}

    def _format_research_report(
        self, query: str, full_report: str, stats: dict, elapsed: float,
        figure_warnings: Optional[list] = None,
    ) -> str:
        """Format research report (markdown only — sources/findings handled by frontend)."""
        full_report = strip_thinking(full_report)
        figures = [str(w.get("figure")) for w in figure_warnings or [] if isinstance(w, dict) and w.get("figure")]
        if figures:
            shown = ", ".join(figures[:10]) + (", …" if len(figures) > 10 else "")
            full_report = (
                f"{full_report.rstrip()}\n\n> **Figure check:** {len(figures)} "
                f"figure{'' if len(figures) == 1 else 's'} in this report "
                f"{'was' if len(figures) == 1 else 'were'} not found in the research sources: "
                f"{shown}. Check {'it' if len(figures) == 1 else 'them'} before relying on "
                f"{'it' if len(figures) == 1 else 'them'}.\n"
            )
        summary_lines = [
            f"**Duration:** {elapsed:.1f}s",
            f"**Rounds:** {stats.get('Rounds', stats.get('Findings', '?'))}",
            f"**Queries:** {stats.get('Queries', stats.get('Searches', '?'))}",
            f"**URLs Analyzed:** {stats.get('URLs', '?')}",
        ]
        summary_text = " | ".join(summary_lines)

        formatted = f"""---

## Research Summary

{summary_text}

---

{full_report}
"""
        return formatted

    def _format_error_response(self, error_msg: str, query: str) -> str:
        """Format error response in a user-friendly way."""
        return f"""## Research Engine Unavailable

**Query:** {query}

**Error:** {error_msg}

**Please check:**
1. LLM endpoint is reachable
2. SearXNG is running at the configured instance
3. Application logs for detailed error information

**Troubleshooting:**
- Test basic search: Try the web search toggle first
- Check search config: `/api/search/config`
- Review logs for initialization errors
"""

    def _handle_research_failure(self, query: str, error: str) -> str:
        """Handle research failure with fallback to basic search."""
        try:
            logger.info("Attempting fallback to basic web search...")
            from src.search import comprehensive_web_search

            search_result = comprehensive_web_search(query)

            return f"""## Research Failed - Basic Search Fallback

**Query:** {query}

**Error:** {error}

**Note:** The deep research engine encountered an error. Here are basic search results instead:

---

### Basic Web Search Results

{search_result}

---

**To fix deep research:**
1. Check that your LLM endpoint and search provider are properly configured
2. Verify network connectivity
3. Review application logs for detailed error information

Try the web search toggle for simpler queries, or fix the research engine for comprehensive analysis.
"""

        except Exception as e2:
            logger.error(f"Fallback search also failed: {e2}", exc_info=True)
            return f"""## Complete Research Failure

**Primary Error:** {error}
**Fallback Error:** {str(e2)}

**Please check:**
1. Search provider configuration in Settings -> Search Settings
2. Network connectivity to search APIs
3. Application logs for detailed error information
4. That SearXNG is running (if using SearXNG)

**Debug Info:**
- Search config endpoint: `/api/search/config`
- Test basic search toggle with a simple query first
"""
