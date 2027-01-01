"""Local-route tool schema planning and transport selection for canonical turns.

The fork budgets native tool payloads for local routes by tokens (a share of
the model context window), keeps a sticky payload order across turns of one
conversation, and gives small-context windows a compact tier: fewer tools,
short schemas and core domain tools only. Ollama routes without advertised
native tool support use the textual fenced-tool transport instead of schemas.

This module owns those pure planning decisions. It never grants authority:
callers pass schemas that already survived the server's policy and contract
filtering, and only presentation/order within that set changes here.
"""
from __future__ import annotations

import collections
import logging
import re
import threading
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from src.context_budget import (
    estimate_tool_tokens,
    is_small_context_window,
    tool_schema_token_budget,
)
from src.tool_schemas import small_context_tool_schema

logger = logging.getLogger(__name__)

# Local routes render every schema into the prompt prefix. Keep the payload to
# a token share of the window with a count ceiling as a safety net. Cloud
# routes are not capped.
LOCAL_TOOL_SCHEMA_COUNT_CEILING = 24
SMALL_CONTEXT_TOOL_COUNT_CEILING = 6
SMALL_CONTEXT_RETRIEVAL_K = 4
# Cosine scores from the default English MiniLM tool index: relevant English
# requests land around 0.28-0.56, unrelated tools around 0.10-0.16. Non-English
# requests are routed by deterministic keyword/contract hints before this.
SMALL_CONTEXT_RETRIEVAL_MIN_SCORE = 0.2
STICKY_RETRIEVAL_MIN_SCORE = 0.25
TOOL_SELECTION_TIMEOUT_SECONDS = 1.5

# Priority tiers for the cap (lower = kept first).
TOOL_RANK_PINNED = 0      # always-on loop primitives and per-request forced tools
TOOL_RANK_REQUESTED = 0.4  # effect the request names, offered pending approval
TOOL_RANK_CORE = 1        # core tools of this turn's classified domains
TOOL_RANK_INTENT = 2      # other explicit intent (keywords, documents, uploads, skills)
TOOL_RANK_STICKY = 3      # carried over from earlier turns of the conversation
TOOL_RANK_RETRIEVED = 4   # similarity retrieval only
TOOL_RANK_DEFAULT = 5     # admin expansion and everything else

ALWAYS_PINNED = frozenset({"ask_user", "manage_memory", "update_plan"})

# The few tools of each domain that cover most requests. Small-context models
# get only these instead of the whole domain pack; every route ranks them
# ahead of the rest of the pack when the payload is capped.
DOMAIN_CORE_TOOLS = {
    "web": ("web_search", "web_fetch"),
    "documents": ("create_document", "edit_document"),
    "email": ("list_emails", "read_email", "send_email"),
    "cookbook": ("list_served_models",),
    "notes_calendar_tasks": ("manage_notes", "manage_calendar"),
    "ui": ("ui_control",),
    "sessions": ("list_sessions", "manage_session"),
    "files": ("read_file", "ls", "grep"),
    "settings": ("manage_settings",),
    "contacts": ("resolve_contact",),
    "integrations": ("api_call",),
}
# What a coding turn cannot do without, kept first when a workspace is granted.
WORKSPACE_ESSENTIALS = ("read_file", "bash", "edit_file", "write_file")

CORE_TOOLS = frozenset(
    name for names in DOMAIN_CORE_TOOLS.values() for name in names
) | frozenset({"manage_tasks"})

# Admin/management expansion tools dropped in the small-context tier unless
# the turn explicitly requires them.
ADMIN_TOOLS = frozenset({
    "manage_session", "manage_skills", "manage_tasks",
    "manage_endpoints", "manage_mcp", "manage_webhooks", "manage_tokens",
    "manage_documents", "manage_settings", "create_session", "list_sessions",
    "send_to_session", "search_chats", "pipeline", "ask_teacher", "list_models",
    "list_cached_models", "list_downloads", "list_cookbook_servers",
    "list_serve_presets", "list_served_models", "tail_serve_output", "search_hf_models",
})
ADMIN_SCHEMA_NAMES = frozenset({
    "manage_session", "manage_skills", "manage_tasks",
    "manage_endpoints", "manage_mcp", "manage_webhooks", "manage_tokens",
    "create_session", "list_sessions", "send_to_session", "pipeline",
    "ask_teacher", "list_models", "search_chats",
})

# Hosts whose endpoints natively support OpenAI-style function calling.
API_HOSTS = frozenset([
    "api.openai.com", "api.anthropic.com",
    "openrouter.ai", "api.groq.com",
    "api.mistral.ai", "api.cohere.com",
    "api.deepseek.com", "deepseek.com",
    "api.together.xyz", "api.fireworks.ai",
    "api.perplexity.ai", "api.x.ai",
    "ollama.com", "api.venice.ai", "api.kimi.com",
    "api.githubcopilot.com",
])
_MODEL_TOOL_KEYWORDS = (
    "gpt-4", "gpt-5", "gpt-o", "claude", "gemini", "gemma",
    "qwen3", "qwen4", "qwen35", "qwen2.5", "mixtral", "mistral", "llama-3.1", "llama-3.2",
    "llama-3.3", "llama-4", "llama3.1", "llama3.2", "llama3.3", "llama4",
    "minimax", "kimi", "yi-", "phi-3", "phi-4", "command-r",
    "glm-4", "internlm", "hermes", "deepseek-v", "deepseek-chat",
)
_MODEL_NO_TOOLS = ("deepseek-r1",)
_MODEL_TEXT_DEFAULT = ("gpt-oss",)


def schema_name(schema) -> str:
    if not isinstance(schema, dict):
        return ""
    function = schema.get("function")
    if isinstance(function, dict) and function.get("name"):
        return str(function["name"])
    return str(schema.get("name") or "")


def canonical_name(name: str) -> str:
    """Match ``src.turn_contract.canonical_tool`` for MCP email aliases."""
    name = str(name or "")
    return name.rsplit("__", 1)[-1] if name.startswith("mcp__email__") else name


def plan_tool_schemas(
    schemas,
    *,
    ranks: Optional[Dict[str, float]] = None,
    established_order=(),
    token_budget: Optional[int] = None,
    max_count: Optional[int] = None,
    transform=None,
) -> List[Dict]:
    """Deterministically cap and order a native tool payload.

    Tools are admitted in (rank, canonical position) order while they fit
    ``token_budget`` and ``max_count``; rank-0 (pinned) tools are always kept.
    The kept tools are emitted with ``established_order`` names first, in that
    order, then the rest in canonical order — so an unchanged selection yields
    a byte-identical payload and a newly needed tool is appended instead of
    reshuffling the prefix. ``transform`` (e.g. short small-context schemas) is
    applied before costing.
    """
    ranks = ranks or {}
    items = []
    seen = set()
    for schema in schemas or ():
        name = schema_name(schema)
        if not name or name in seen:
            continue
        seen.add(name)
        items.append((name, transform(schema) if transform else schema))
    position = {name: index for index, (name, _schema) in enumerate(items)}
    by_priority = sorted(
        items,
        key=lambda item: (ranks.get(item[0], TOOL_RANK_DEFAULT), position[item[0]]),
    )
    kept: Dict[str, Dict] = {}
    used = 0
    for name, schema in by_priority:
        rank = ranks.get(name, TOOL_RANK_DEFAULT)
        cost = estimate_tool_tokens([schema])
        if rank != TOOL_RANK_PINNED:
            if max_count is not None and len(kept) >= max_count:
                continue
            if token_budget is not None and used + cost > token_budget:
                continue
        kept[name] = schema
        used += cost
    established = []
    for name in established_order or ():
        if name in kept and name not in established:
            established.append(name)
    rest = [name for name, _schema in items if name in kept and name not in established]
    return [kept[name] for name in established + rest]


class StickyToolSets:
    """Bounded in-memory LRU of the last tool list sent per conversation route."""

    def __init__(self, max_entries: int = 256):
        self._max_entries = max_entries
        self._entries: "collections.OrderedDict[tuple, tuple]" = collections.OrderedDict()
        self._lock = threading.Lock()

    def get(self, key) -> Optional[tuple]:
        if key is None:
            return None
        with self._lock:
            names = self._entries.get(key)
            if names is not None:
                self._entries.move_to_end(key)
            return names

    def put(self, key, names) -> None:
        if key is None:
            return
        with self._lock:
            self._entries[key] = tuple(names)
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


sticky_tool_sets = StickyToolSets()


def sticky_tool_key(owner, session_id, endpoint_url, model, plan_mode) -> Optional[tuple]:
    """Key for the per-conversation tool list; None without a session id."""
    if not session_id:
        return None
    return (
        str(owner or ""),
        str(session_id),
        str(endpoint_url or "").rstrip("/"),
        str(model or ""),
        bool(plan_mode),
    )


def is_local_tool_route(endpoint_url: str) -> bool:
    """Routes whose tool payload is capped and kept sticky."""
    url = endpoint_url or ""
    try:
        from src.llm_core import _is_ollama_native_url, _is_ollama_openai_compat_url

        if _is_ollama_native_url(url) or _is_ollama_openai_compat_url(url):
            return True
    except Exception:
        pass
    try:
        from src.model_context import is_local_endpoint

        return bool(is_local_endpoint(url))
    except Exception:
        return False


def is_ollama_tool_route(endpoint_url: str) -> bool:
    """True for native Ollama or Ollama's OpenAI-compatible surface."""
    url = endpoint_url or ""
    try:
        from src.llm_core import _is_ollama_native_url, _is_ollama_openai_compat_url

        return bool(_is_ollama_native_url(url) or _is_ollama_openai_compat_url(url))
    except Exception:
        return False


def _endpoint_lookup_keys(endpoint_url: str) -> List[str]:
    raw = (endpoint_url or "").strip()
    keys: List[str] = []

    def add(value: str):
        value = (value or "").strip()
        if value and value not in keys:
            keys.append(value)
        trimmed = value.rstrip("/")
        if trimmed and trimmed not in keys:
            keys.append(trimmed)
        if trimmed and f"{trimmed}/" not in keys:
            keys.append(f"{trimmed}/")

    add(raw)
    try:
        from src.endpoint_resolver import normalize_base

        add(normalize_base(raw))
    except Exception:
        pass
    return keys


def route_tool_mode(
    endpoint_url: str,
    model: str,
    owner: Optional[str] = None,
    headers: Optional[Dict] = None,
) -> tuple[bool, bool, bool]:
    """Resolve tool transport behavior for the active model route.

    Returns ``(is_api_model, is_native_ollama, is_ollama_openai_compat)``.
    Local Ollama routes default to the textual fenced-tool transport unless
    the endpoint explicitly enables native tools or the model advertises
    ``tools`` capability. Other routes keep the provider/name heuristic.
    """
    from src.model_profiles import ODYSSEUS_COMPACT_TOOL_SCHEMA_PROFILE, tool_schema_profile

    model_lc = (model or "").lower()
    if tool_schema_profile(model) == ODYSSEUS_COMPACT_TOOL_SCHEMA_PROFILE:
        return True, False, False
    endpoint_supports: Optional[bool] = None
    try:
        from core.database import SessionLocal as _SL, ModelEndpoint as _ME

        db = _SL()
        try:
            endpoints = []
            seen_ids = set()
            for key in _endpoint_lookup_keys(endpoint_url):
                query = db.query(_ME).filter(_ME.base_url == key)
                if owner:
                    from src.auth_helpers import owner_filter

                    query = owner_filter(query, _ME, owner)
                rows = query.all() if hasattr(query, "all") else [query.first()]
                for row in rows:
                    row_id = getattr(row, "id", None)
                    if row is not None and row_id not in seen_ids:
                        seen_ids.add(row_id)
                        endpoints.append(row)
            endpoint = None
            if headers is not None:
                from src.endpoint_resolver import build_headers, resolve_endpoint_runtime

                expected_headers = {
                    str(key).lower(): str(value)
                    for key, value in (headers or {}).items()
                }
                for candidate in endpoints:
                    runtime_base, api_key = resolve_endpoint_runtime(candidate, owner=owner)
                    candidate_headers = {
                        str(key).lower(): str(value)
                        for key, value in build_headers(api_key, runtime_base).items()
                    }
                    if candidate_headers == expected_headers:
                        endpoint = candidate
                        break
            elif endpoints:
                endpoint = endpoints[0]
            if endpoint is not None:
                endpoint_supports = endpoint.supports_tools
        finally:
            db.close()
    except Exception as exc:
        logger.debug("endpoint supports_tools lookup failed: %s", exc)

    model_supports_tools = any(kw in model_lc for kw in _MODEL_TOOL_KEYWORDS)
    model_no_tools = any(kw in model_lc for kw in _MODEL_NO_TOOLS)
    model_text_default = any(kw in model_lc for kw in _MODEL_TEXT_DEFAULT)
    from src.llm_core import _is_ollama_native_url, _is_ollama_openai_compat_url

    is_ollama_native = _is_ollama_native_url(endpoint_url or "")
    ollama_openai_compat = _is_ollama_openai_compat_url(endpoint_url or "")
    ollama_route = is_ollama_native or ollama_openai_compat

    # gpt-oss stays on the textual transport by default (including non-Ollama
    # servers) but Ollama's /api/show advertises `tools` for it, so trust that
    # explicit capability report on Ollama routes. deepseek-r1 remains a hard
    # no-tools family on Ollama routes because Ollama rejects schemas for it
    # despite reports; capable non-Ollama deployments may opt in explicitly.
    capability_tools: Optional[bool] = None
    if endpoint_supports is None and ollama_route and not model_no_tools:
        try:
            from src.ollama_capabilities import supports_tool_calls

            capability_tools = supports_tool_calls(endpoint_url or "", model)
        except Exception:
            capability_tools = None

    if endpoint_supports is False or (model_no_tools and ollama_route):
        is_api_model = False
    elif endpoint_supports is True:
        is_api_model = True
    elif ollama_route:
        is_api_model = capability_tools is True
    elif model_no_tools or model_text_default:
        is_api_model = False
    else:
        is_api_model = any(host in (endpoint_url or "") for host in API_HOSTS) or model_supports_tools
    return is_api_model, is_ollama_native, ollama_openai_compat


def plan_route_tool_schemas(
    schemas,
    *,
    endpoint_url: str,
    model: str,
    owner=None,
    session_id=None,
    plan_mode: bool = False,
    context_window: int = 0,
    ranks: Optional[Dict[str, float]] = None,
    relevant_tools=None,
    forced_tools=None,
    contract=None,
    exact_approval_name: Optional[str] = None,
    approved_plan: Optional[str] = None,
    request_text: str = "",
) -> List[Dict]:
    """Apply the local-route token/count cap, small tier and sticky order."""
    schemas = list(schemas or ())
    if not is_local_tool_route(endpoint_url):
        return schemas
    selection_mode = getattr(contract, "selection_mode", None) if contract is not None else None
    canonical_contract = selection_mode == "canonical"
    window = int(context_window or 0)
    small = is_small_context_window(window)
    ranks = dict(ranks or {})
    protected = set(forced_tools or ())
    protected.update(getattr(contract, "required", ()) or ())
    if exact_approval_name:
        protected.add(exact_approval_name)
    if small:
        protected_canonical = {canonical_name(name) for name in protected}
        if (not (approved_plan and str(approved_plan).strip())
                and "update_plan" not in protected_canonical):
            schemas = [
                s for s in schemas if canonical_name(schema_name(s)) != "update_plan"
            ]
        if canonical_contract or not (contract is not None and getattr(contract, "offered", None)):
            explicit = {canonical_name(name) for name in
                        protected | set(relevant_tools or ())
                        | {name for name, rank in ranks.items() if rank == TOOL_RANK_REQUESTED}}
            schemas = [
                s for s in schemas
                if canonical_name(schema_name(s)) not in ADMIN_TOOLS
                or canonical_name(schema_name(s)) in explicit
            ]
    for name in protected:
        ranks[name] = TOOL_RANK_PINNED
    for name in ALWAYS_PINNED:
        if name != "update_plan" or (approved_plan and str(approved_plan).strip()):
            ranks.setdefault(name, TOOL_RANK_PINNED)
    for name in relevant_tools or ():
        ranks.setdefault(name, TOOL_RANK_INTENT)
    if contract is not None and not canonical_contract:
        # An admitted out-of-band contract is already the authoritative offer:
        # never let the local presentation cap drop a contract tool (matching
        # the legacy pinned contract-offered set). Canonical full-inventory
        # contracts are still budgeted and ordered for local routes so prompt
        # prefix bloat does not destroy KV-cache reuse or prefill latency.
        for name in getattr(contract, "offered", ()) or ():
            ranks[name] = TOOL_RANK_PINNED
    sticky_key = sticky_tool_key(owner, session_id, endpoint_url, model, plan_mode)
    established = sticky_tool_sets.get(sticky_key) or ()
    for name in established:
        ranks.setdefault(name, TOOL_RANK_STICKY)
        ranks.setdefault(canonical_name(name), TOOL_RANK_STICKY)
    if small:
        # Lead tool of each domain outranks its siblings, matching the fork's
        # deterministic domain-core ordering under a tight small-window cap.
        for domain_index, names in enumerate(DOMAIN_CORE_TOOLS.values()):
            for core_index, name in enumerate(names):
                priority = TOOL_RANK_CORE + domain_index / 100 + core_index / 10
                if ranks.get(name, TOOL_RANK_DEFAULT) > priority:
                    ranks[name] = priority
        # A turn grants whole packs at one rank, and the cap would then keep
        # whichever names sort first. Prefer tools the request names, then each
        # pack's core tools.
        words = {word.rstrip("s") for word in re.findall(r"[a-z]+", str(request_text or "").lower())}
        leads = {name: index for index, name in enumerate(dict.fromkeys(
            name for names in DOMAIN_CORE_TOOLS.values() for name in names))}
        for name, rank in list(ranks.items()):
            if rank == TOOL_RANK_CORE and name in WORKSPACE_ESSENTIALS:
                ranks[name] = 0.5 + WORKSPACE_ESSENTIALS.index(name) / 100
            elif rank in (TOOL_RANK_REQUESTED, TOOL_RANK_CORE):
                parts = [part.rstrip("s") for part in name.split("_")]
                named = sum(part in words for part in parts)
                ranks[name] = (rank - 0.1 * min(named, 3) + 0.02 * min(len(parts) - named, 4)
                               - (0.05 - leads[name] / 1000 if name in leads else 0))
        priority = TOOL_RANK_CORE + len(DOMAIN_CORE_TOOLS) / 100
        if ranks.get("manage_tasks", TOOL_RANK_DEFAULT) > priority:
            ranks["manage_tasks"] = priority
    elif canonical_contract:
        # On local full-inventory canonical turns, prefer everyday non-admin
        # core domain tools ahead of ambient admin/management schemas so the
        # cap trims low-frequency expansion schemas first.
        for name in CORE_TOOLS - ADMIN_TOOLS:
            ranks.setdefault(name, TOOL_RANK_RETRIEVED)
    if canonical_contract and re.search(
        r"\b(?:e-?mails?|mails?|gmail|inbox|mailbox|correos?|buz[oó]n|bandeja de entrada)\b",
        request_text or "", re.I,
    ):
        from backend.agent.capabilities import EMAIL_CHANGE_TOOLS, requested_email_changes

        # A mailbox change needs a successful lookup first. Approval-only
        # operations must not crowd that lookup or the ordered change out.
        ordered = requested_email_changes(request_text)
        if ordered or not small:
            for name in ("search_emails", "list_emails", *ordered):
                ranks[name] = min(ranks.get(name, TOOL_RANK_DEFAULT), TOOL_RANK_REQUESTED / 2)
        if not small:
            for name in EMAIL_CHANGE_TOOLS | {"mark_email_read", "read_email"}:
                ranks[name] = min(ranks.get(name, TOOL_RANK_DEFAULT), TOOL_RANK_REQUESTED)
    raw_ranks = dict(ranks)
    for schema in schemas:
        raw = schema_name(schema)
        canonical = canonical_name(raw)
        if canonical in ranks:
            raw_ranks[raw] = ranks[canonical]
        elif raw in ranks:
            raw_ranks[canonical] = ranks[raw]
    planned = plan_tool_schemas(
        schemas,
        ranks=raw_ranks,
        established_order=established,
        token_budget=tool_schema_token_budget(window),
        max_count=(
            SMALL_CONTEXT_TOOL_COUNT_CEILING if small else LOCAL_TOOL_SCHEMA_COUNT_CEILING
        ),
        transform=small_context_tool_schema if small else None,
    )
    names = [schema_name(schema) for schema in planned]
    if names:
        sticky_tool_sets.put(sticky_key, names)
    if len(planned) < len(schemas):
        logger.info(
            "[tool-planning] capped local tools %s -> %s (window=%s, small=%s)",
            len(schemas), len(planned), window, small,
        )
    return planned
