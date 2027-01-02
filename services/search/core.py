"""Core search orchestrators: searxng_search_results, comprehensive_web_search, config, cache invalidation."""

import json
import logging
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, Optional, List, Set, Tuple
from urllib.parse import urlparse
from src.constants import (
    ARXIV_API_URL,
    OPENALEX_API_URL,
    SCHOLARLY_LOOKUP_TOTAL_BUDGET,
)
from src.search_intent import (
    SEARCH_STOPWORDS,
    SHORT_QUERY_SUBJECTS,
    detect_query_language,
    fold_accents,
    unicode_tokens,
)
from src.search_passages import search_excerpt

import httpx

from .analytics import (
    NetworkError,
    ParseError,
    RateLimitError,
    error_logger,
    _record_query,
)
from .cache import (
    SEARCH_CACHE_DIR,
    search_cache_index,
    generate_cache_key,
    cleanup_cache,
)
from .query import _cache_duration_for_query
from .ranking import (
    date_label_for_kind,
    format_published_label,
    is_within_time_window,
    rank_search_results,
    rrf_merge_results,
)
from .providers import (
    refused_engines,
    searxng_search_api,
    brave_search,
    duckduckgo_search,
    google_pse_search,
    tavily_search,
    serper_search,
    you_com_search,
    exa_mcp_search,
    bing_news_rss_search,
    hn_algolia_search,
    clear_last_provider_outcome,
    get_last_provider_outcome,
    get_provider_health,
    is_provider_cooled_down,
    reset_provider_health,
    _get_safesearch_level,
    _get_search_settings,
    _get_provider_key,
    _get_result_count,
)
from .content import (
    fetch_webpage_content,
    extract_key_points,
    get_tldr,
    extract_quotes,
    extract_statistics,
)

logger = logging.getLogger(__name__)

# Per-context final search state recorded by searxng_search_results so async
# callers executing inside run_in_executor can return honest states across threads.
_last_search_state: ContextVar[Optional[str]] = ContextVar("odysseus_last_search_state", default=None)


def clear_last_search_state() -> None:
    _last_search_state.set(None)


def get_last_search_state() -> Optional[str]:
    return _last_search_state.get()


def _classify_provider_attempts_state(provider_attempts: Dict[str, str]) -> str:
    """Classify an empty provider-chain run as ``rate_limited``, ``failed``, or ``empty``.

    Resolves ``cooldown`` entries against the underlying status in
    ``get_provider_health()`` so auth/network cooldowns report ``failed`` rather
    than falsely telling callers they were rate-limited.
    """
    if not provider_attempts:
        return "empty"
    health = get_provider_health()
    any_rate_limited = False
    any_errors = False
    for key, reason in provider_attempts.items():
        if reason.startswith(("rate_limited", "captcha", "quota_exhausted")):
            any_rate_limited = True
        elif reason.startswith(("error", "http_error", "network_error", "auth_error", "parse_error")):
            any_errors = True
        elif reason.startswith("cooldown"):
            base_prov = key.split(":", 1)[0]
            underlying = str((health.get(base_prov) or {}).get("status") or "").lower()
            if underlying in {"auth_error", "network_error", "http_error", "parse_error"}:
                any_errors = True
            else:
                any_rate_limited = True
    if any_errors:
        return "failed"
    if any_rate_limited:
        return "rate_limited"
    return "empty"

# ========= CONFIG =========
SEARCH_CONFIG: Dict[str, Any] = {
    "primary_provider": "searxng",
}


def _is_secret_key(name: str) -> bool:
    """True for config keys that hold a credential (e.g. ``brave_api_key``)."""
    return name.endswith(("_api_key", "_key", "_token", "_secret"))


def get_search_config() -> Dict[str, Any]:
    """Get current search configuration including active provider info.

    Never returns stored API keys: callers — including the unauthenticated
    ``GET /api/search/config`` route — only need key *presence* via
    ``has_api_key``, not the secret itself (#1661).
    """
    config = SEARCH_CONFIG.copy()
    settings = _get_search_settings()
    provider = settings.get("search_provider", "searxng")
    config["active_provider"] = provider
    config["has_api_key"] = bool(_get_provider_key(provider))
    config["result_count"] = _get_result_count()
    if provider == "searxng":
        from .providers import _get_search_instance
        config["search_url"] = _get_search_instance()
    # Strip any string-valued credential so secrets never reach the response;
    # the boolean has_api_key flag (presence only) is preserved.
    return {
        k: v for k, v in config.items()
        if not (isinstance(v, str) and _is_secret_key(k))
    }


def update_search_config(api_key: str = None, **kwargs):
    """Merge non-secret search config into SEARCH_CONFIG.

    Provider API keys are intentionally NOT cached here. They are read on demand
    from settings/env via ``_get_provider_key`` (e.g. ``brave_search``), so the
    previous ``SEARCH_CONFIG["brave_api_key"] = api_key`` cache was never used
    for search and only leaked the decrypted key through ``get_search_config`` /
    ``GET /api/search/config`` (#1661). ``api_key`` is accepted for backward
    compatibility but no longer stored.
    """
    for k, v in kwargs.items():
        if not _is_secret_key(k):
            SEARCH_CONFIG[k] = v
    reset_provider_health()


def _call_provider(provider_name: str, query: str, count: int, time_filter: str = None) -> List[dict]:
    """Call a search provider by name. Returns list of results or empty list."""
    if provider_name == "searxng":
        return searxng_search_api(query, count, time_filter=time_filter)
    elif provider_name == "searxng_yep":
        return searxng_search_api(
            query, count, time_filter=time_filter, engines="yep", provider_label="searxng_yep",
        )
    elif provider_name == "brave":
        return brave_search(query, count, time_filter)
    elif provider_name == "duckduckgo":
        return duckduckgo_search(query, count, time_filter)
    elif provider_name == "google_pse":
        return google_pse_search(query, count, time_filter)
    elif provider_name == "tavily":
        return tavily_search(query, count, time_filter)
    elif provider_name == "serper":
        return serper_search(query, count, time_filter)
    elif provider_name == "you_com":
        return you_com_search(query, count, time_filter)
    elif provider_name == "exa_mcp":
        return exa_mcp_search(query, count, time_filter)
    elif provider_name == "bing_news_rss":
        return bing_news_rss_search(query, count, time_filter)
    elif provider_name == "hn_algolia":
        return hn_algolia_search(query, count, time_filter)
    return []


# If the self-hosted SearXNG instance is up but all enabled engines return
# empty, fall back to the configured chain (users can add exa_mcp,
# bing_news_rss, hn_algolia, you_com, brave, tavily, etc. in Settings).
_FALLBACK_ORDER = ["duckduckgo"]


def _configured_fallback_list(settings: dict) -> List[str]:
    """Return configured fallbacks, preserving an explicit empty list ``[]``."""
    if "search_fallback_chain" in settings and settings["search_fallback_chain"] is not None:
        raw = settings["search_fallback_chain"]
        if isinstance(raw, str):
            return [s.strip() for s in raw.split(",") if s.strip()]
        if isinstance(raw, (list, tuple)):
            return [str(s).strip() for s in raw if str(s).strip()]
    return list(_FALLBACK_ORDER)


def _build_provider_chain(primary: str) -> List[str]:
    """Build ordered list: primary first, then configured/default fallbacks."""
    chain = [primary]
    settings = _get_search_settings()
    fallbacks = _configured_fallback_list(settings)
    explicit_empty = ("search_fallback_chain" in settings
                      and settings.get("search_fallback_chain") is not None
                      and not fallbacks)
    for fb in fallbacks:
        if fb and fb != primary and fb not in chain and fb != "disabled":
            chain.append(fb)
    if explicit_empty:
        return [provider for provider in chain if provider and provider != "disabled"][:1]
    from .providers import provider_configured
    configured = [provider for provider in chain if provider_configured(provider)]
    for provider in set(chain) - set(configured):
        logger.warning("Skipping unconfigured search provider: %s", provider)
    return configured


_SEARCH_QUERY_FILLER = set(SEARCH_STOPWORDS) | {
    "what's", "news", "headlines", "breaking",
    "release", "releases", "version", "versions", "versiones", "changelog",
    "github", "gitlab", "lanzamiento", "lanzamientos", "noticias", "titulares",
    "actualidad", "novedades",
    "weather", "forecast", "forecasts", "tomorrow", "hourly", "tiempo", "clima",
    "daily", "temperature", "temperatures", "conditions", "rain", "raining",
    "chance", "precipitation",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
    "agosto", "septiembre", "octubre", "noviembre", "diciembre",
}

_SHORT_QUERY_SUBJECTS = set(SHORT_QUERY_SUBJECTS)

_EMPTY_RESULT_RELAXATION_TERMS = {
    "find", "search", "lookup", "look", "online", "official", "source",
    "sources", "english", "download", "please", "latest", "current",
    "busca", "buscar", "encuentra", "encontrar", "oficial", "oficiales",
    "fuente", "fuentes", "espanol", "descargar", "favor", "ultimo", "ultima",
    "ultimos", "ultimas", "actual", "actuales",
}


def _relaxed_query_after_empty(query: str) -> str:
    """Remove request scaffolding once an exact provider query returns nothing.

    Preserves Unicode letters (accents, ñ, etc.) and version separators.
    """
    if re.search(r'\b\w+:|["\u201c\u201d]|(?:^|\s)-\S', str(query or "")):
        return ""
    tokens = re.findall(r"[^\W_](?:[^\W_]|[.+-])*", str(query or ""))
    retained = [
        token for token in tokens
        if fold_accents(token).casefold() not in _EMPTY_RESULT_RELAXATION_TERMS
    ]
    relaxed = " ".join(retained).strip()
    return relaxed if len(retained) >= 2 and relaxed.casefold() != str(query or "").strip().casefold() else ""


def _empty_result_query_relaxations(query: str) -> list[str]:
    """Return bounded increasingly broad discovery queries for an empty SERP."""
    first = _relaxed_query_after_empty(query)
    candidates = [first] if first else []
    if first:
        document_terms = {
            "manual", "manuals", "manuales", "guide", "guides", "guia", "guias",
            "instructions", "instruction", "instrucciones",
            "operator", "owners", "owner", "pdf", "documentation",
            "documentacion", "docs",
        }
        entity_tokens = [
            token for token in first.split()
            if fold_accents(token).casefold() not in document_terms
        ]
        entity_query = " ".join(entity_tokens).strip()
        if len(entity_tokens) >= 2 and entity_query.casefold() != first.casefold():
            candidates.append(entity_query)
    return list(dict.fromkeys(candidate for candidate in candidates if candidate))

_WEATHER_QUERY_HINTS = {
    "weather", "forecast", "forecasts", "temperature", "temperatures",
    "rain", "raining", "precipitation", "humid", "humidity", "wind",
    "clima", "tiempo", "pronostico", "temperatura", "lluvia",
}
_WEATHER_RESULT_HINTS = {
    "weather", "forecast", "temperature", "temperatures", "rain",
    "precipitation", "humidity", "wind", "accuweather", "meteoblue",
    "weather-atlas", "weather25", "weather365", "easeweather",
    "tiempo", "clima", "eltiempo", "aemet", "temperatura", "lluvia",
}


def _meaningful_query_terms(query: str) -> list[str]:
    return [
        term
        for term in unicode_tokens(query, fold=True)
        if (len(term) > 2 or term in _SHORT_QUERY_SUBJECTS)
        and not term.isdigit()
        and term not in _SEARCH_QUERY_FILLER
    ]


# Leading function/auxiliary words carry no entity signal. They are kept out
# of _SEARCH_QUERY_FILLER (which gates overall query meaningfulness) and
# applied only to the document-cue entity test below, where taking the *first*
# surviving token as the entity otherwise picks "how"/"i"/"best" and rejects
# every genuinely relevant result.
_QUERY_FUNCTION_WORDS = frozenset({
    "how", "to", "i", "we", "you", "your", "my", "our", "me", "us",
    "a", "an", "is", "are", "was", "were", "do", "does", "did", "can",
    "could", "should", "would", "will", "get", "getting", "got",
    "there", "here", "need", "needed", "want", "looking", "show", "give",
    "help", "best", "good", "top", "recommended", "some", "it", "its",
    "of", "in", "on", "at", "by", "or", "and", "be", "have", "has",
})


def _result_has_query_overlap(query: str, result: dict) -> bool:
    terms = _meaningful_query_terms(query)
    if not terms:
        return True
    text = fold_accents(" ".join(
        str(result.get(key) or "")
        for key in ("title", "snippet", "url")
    )).casefold()
    ordered_query_tokens = unicode_tokens(query, fold=True)
    query_tokens = set(ordered_query_tokens)
    if query_tokens & _WEATHER_QUERY_HINTS:
        return (
            any(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text) for term in terms)
            and any(marker in text for marker in _WEATHER_RESULT_HINTS)
        )
    result_tokens = set(unicode_tokens(text, fold=False))

    document_cues = {
        "manual", "manuals", "manuales", "guide", "guides", "guia", "guias",
        "instructions", "instruction", "instrucciones",
        "documentation", "documentacion", "docs", "pdf", "handbook",
    }
    if query_tokens & document_cues:
        entity_fillers = _SEARCH_QUERY_FILLER | document_cues | _QUERY_FUNCTION_WORDS | {
            "english", "espanol", "operator", "owner", "owners", "user",
            "usuario", "installation", "instalacion",
        }
        entity_terms = [
            token for token in ordered_query_tokens
            if token not in entity_fillers and not token.isdigit()
        ]
        if entity_terms and not (set(entity_terms) & result_tokens):
            return False
        model_numbers = {token for token in ordered_query_tokens if token.isdigit()}
        temporal_years = set(re.findall(
            r'\b(?:latest|current|updated|as\s+of|actualizado)\s+(20\d{2})\b',
            fold_accents(str(query or '')), re.I,
        ))
        model_numbers -= temporal_years
        if model_numbers and not model_numbers.issubset(result_tokens):
            return False

    def lexical_root(word: str) -> str:
        for suffix in (
            "ation", "ition", "acion", "icion", "miento", "ence", "ance",
            "ment", "ents", "ent", "ant", "ing", "ed", "es", "s",
        ):
            if word.endswith(suffix) and len(word) - len(suffix) >= 6:
                return word[:-len(suffix)]
        return word

    result_roots = {lexical_root(token) for token in result_tokens}
    matched_terms = {
        term for term in terms
        if term in result_tokens or lexical_root(term) in result_roots
    }
    minimum_matches = 2 if len(set(terms)) >= 4 else 1
    return len(matched_terms) >= minimum_matches


def _split_relevance_results(
    query: str,
    results: list[dict],
    *,
    allow_cross_lingual_keep: bool = True,
) -> Tuple[list[dict], list[dict]]:
    """Split provider results into ``(relevant, scoped_fallback)``.

    Explicit ``site:`` constraints are always strict. Keeping ``relevant``
    separate from ``scoped_fallback`` lets the provider chain try another
    provider when every row is off-topic instead of stopping prematurely.
    """
    if not results:
        return [], []
    scoped = [result for result in results if _result_matches_site_scope(query, result)]
    if not scoped:
        return [], []
    relevant = [result for result in scoped if _result_has_query_overlap(query, result)]
    # Cross-lingual safeguard: on non-English primary queries (e.g. Spanish asking
    # about a global tech topic), 1 low-quality native page matching lexical overlap
    # must not evict strong English primary sources returned by the same engine.
    # Disabled for secondary freshness supplements so unrelated rows are never fused.
    if (
        allow_cross_lingual_keep
        and detect_query_language(query) != "auto"
        and len(relevant) == 1
        and len(scoped) >= 3
    ):
        return scoped, scoped
    return relevant, scoped


def _filter_low_relevance_results(query: str, results: list[dict]) -> list[dict]:
    relevant, scoped = _split_relevance_results(query, results)
    return relevant or scoped


def _result_matches_site_scope(query: str, result: dict) -> bool:
    """Enforce explicit site constraints even when a provider ignores them."""
    scopes = re.findall(r'(?<!\S)(-?)site:([^\s()]+)', query, re.IGNORECASE)
    if not scopes:
        return True
    try:
        target = urlparse(str(result.get("url") or ""))
        if target.scheme not in {"https", "http"} or not target.hostname:
            return False
        host = target.hostname.lower().rstrip(".")
        included = []
        for excluded, scope in scopes:
            parsed = urlparse(scope if "://" in scope else "https://" + scope)
            domain = (parsed.hostname or "").lower().rstrip(".")
            matches = bool(domain) and (host == domain or host.endswith("." + domain))
            if parsed.path and parsed.path != "/":
                matches = matches and target.path.startswith(parsed.path)
            if excluded and matches:
                return False
            if not excluded:
                included.append(matches)
        return any(included) if included else True
    except ValueError:
        return False


_SCHOLARLY_QUERY_CUE_RE = re.compile(
    r"\b(?:paper|preprint|arxiv|proceedings|table\s+\d+|figure\s+\d+|"
    r"appendix\s+[a-z0-9]+|benchmark(?:s)?)\b",
    re.IGNORECASE,
)
_SCHOLARLY_TITLE_FILLER = {
    "what", "whats", "what's", "which", "when", "where", "year", "from",
    "any", "info", "information", "details", "update", "updates",
    "with", "this", "that", "search", "lookup", "look", "find", "tell",
    "about", "quick", "please", "pls", "official", "links", "source",
    "sources", "news", "headlines", "breaking", "latest", "current",
    "newest", "recent", "today", "now", "the", "and", "or", "but", "are",
    "was", "were", "does", "did", "can", "could", "should", "would", "will",
    "has", "have", "had", "for", "into", "onto", "near", "over", "under",
    "paper", "preprint", "arxiv", "proceedings", "table", "figure",
    "appendix", "authors", "author", "extract", "locate", "read",
}
_ARXIV_IDENTIFIER_RE = re.compile(
    r"(?i)(?:\barxiv\s*:\s*|\barxiv\.org/(?:abs|pdf|html)/)?"
    r"(?P<identifier>\d{4}\.\d{4,5}(?:v\d+)?)\b"
)
_FORMAL_PUBLICATION_CUE_RE = re.compile(
    r"\b(?:publish(?:ed|ing|cation)?|venue|conference|journal|proceedings|doi)\b",
    re.IGNORECASE,
)


def _exact_arxiv_identifier_results(query: str) -> list[dict]:
    """Return deterministic official landing pages for explicit arXiv IDs."""
    seen: set[str] = set()
    results: list[dict] = []
    for match in _ARXIV_IDENTIFIER_RE.finditer(str(query or "")):
        identifier = match.group("identifier")
        canonical = re.sub(r"v\d+$", "", identifier, flags=re.IGNORECASE)
        if canonical in seen:
            continue
        seen.add(canonical)
        results.append({
            "title": f"arXiv:{canonical} — exact identifier match",
            "url": f"https://arxiv.org/abs/{canonical}",
            "snippet": (
                "Official arXiv landing page resolved directly from the exact "
                "identifier in the query."
            ),
            "source": "arxiv",
        })
    return results


def _title_before_explicit_arxiv_identifier(query: str) -> str:
    """Extract a probable title that precedes an explicit arXiv identifier."""

    text = re.sub(r"\s+", " ", str(query or "")).strip()
    match = _ARXIV_IDENTIFIER_RE.search(text)
    if not match or not _FORMAL_PUBLICATION_CUE_RE.search(text):
        return ""
    candidate = text[:match.start()].strip(" \t,;:-'\"")
    candidate = re.sub(
        r"\barxiv(?:\.org)?(?:\s*:\s*|\s+(?:abs|pdf|html)\s*[/ :]*)?$",
        "",
        candidate,
        flags=re.IGNORECASE,
    ).strip(" \t,;:-'\"")
    candidate = re.sub(
        r"^(?:(?:please\s+)?(?:find|locate|search\s+for|look\s+up|verify|check)\s+)"
        r"(?:(?:the|this)\s+)?(?:paper\s+)?",
        "",
        candidate,
        flags=re.IGNORECASE,
    ).strip(" \t,;:-'\"")
    return candidate if len(_normalized_title_terms(candidate)) >= 2 else ""


def _normalized_title_terms(value: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9]+", str(value or "").lower())
        if len(token) > 1 and token not in _SCHOLARLY_TITLE_FILLER
    ]


def _is_distinctive_short_scholarly_title(value: str) -> bool:
    """Recognize compact model/report names without accepting generic phrases."""

    terms = _normalized_title_terms(value)
    if not 1 <= len(terms) <= 2:
        return False
    text = str(value or "").strip()
    return bool(
        re.search(r"\d", text)
        or re.search(r"\b[A-Z][A-Za-z0-9]*-[A-Z][A-Za-z0-9]*\b", text)
    )


def _scholarly_title_from_query(query: str) -> str:
    """Extract a probable paper title only from clearly scholarly searches."""

    text = re.sub(r"\s+", " ", str(query or "")).strip()
    if not text or not _SCHOLARLY_QUERY_CUE_RE.search(text):
        return ""

    quoted = [
        candidate.strip()
        for candidate in re.findall(r'["“”]([^"“”]{4,180})["“”]', text)
        if len(_normalized_title_terms(candidate)) >= 3
        or _is_distinctive_short_scholarly_title(candidate)
    ]
    if quoted:
        return max(quoted, key=lambda candidate: len(_normalized_title_terms(candidate)))

    before_paper = re.search(
        r"(?:^|\b(?:find|locate|read|from|about)\s+)(.{4,160}?)\s+"
        r"(?:paper|preprint)\b",
        text,
        re.IGNORECASE,
    )
    if before_paper:
        candidate = before_paper.group(1).strip(" ,:;-'")
        if (
            len(_normalized_title_terms(candidate)) >= 3
            or _is_distinctive_short_scholarly_title(candidate)
        ):
            return candidate

    before_locator = re.match(
        r"(.{2,80}?)\s+(?:table|figure)\s+\d+\b",
        text,
        re.IGNORECASE,
    )
    if before_locator:
        candidate = before_locator.group(1).strip(" ,:;-'\"")
        if _is_distinctive_short_scholarly_title(candidate):
            return candidate
    return ""


def _result_strongly_matches_title(title: str, result: dict) -> bool:
    wanted = set(_normalized_title_terms(title))
    found = set(_normalized_title_terms(str(result.get("title") or "")))
    if len(wanted) < 2 or not found:
        return False
    overlap = len(wanted & found) / len(wanted)
    return overlap >= (1.0 if len(wanted) == 2 else 0.8)


def _scholarly_user_agent() -> str:
    """Identify this build to the scholarly APIs using the real app version."""
    from src.constants import APP_VERSION

    return f"Odysseus/{APP_VERSION} scholarly-title-resolver"


_scholarly_deadline: ContextVar[Optional[float]] = ContextVar(
    "scholarly_deadline", default=None
)


@contextmanager
def _scholarly_budget():
    """Open one wall-clock budget shared by every hop of a lookup chain."""
    token = _scholarly_deadline.set(
        time.monotonic() + SCHOLARLY_LOOKUP_TOTAL_BUDGET
    )
    try:
        yield
    finally:
        _scholarly_deadline.reset(token)


MAX_SCHOLARLY_REDIRECTS = 3


def _scholarly_api_get(url: str, params: dict) -> Optional[httpx.Response]:
    """GET a scholarly metadata API under the shared outbound policy.

    Returns ``None`` when any destination URL fails the outbound check or the
    caller's budget is already spent, so callers degrade to their next source
    instead of raising. Bounded manual redirects ensure every hop passes
    through ``check_outbound_url`` before the destination is contacted.
    """
    from src.constants import SCHOLARLY_LOOKUP_TIMEOUT
    from src.url_safety import check_outbound_url

    current_url = url
    current_params: Optional[dict] = params

    for _ in range(MAX_SCHOLARLY_REDIRECTS + 1):
        ok, reason = check_outbound_url(current_url, block_private=True)
        if not ok:
            logger.warning("Scholarly lookup blocked for %s: %s", current_url, reason)
            return None

        timeout = SCHOLARLY_LOOKUP_TIMEOUT
        deadline = _scholarly_deadline.get()
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.info("Scholarly lookup budget exhausted before %s", current_url)
                return None
            timeout = min(timeout, remaining)

        response = httpx.get(
            current_url,
            params=current_params,
            headers={"User-Agent": _scholarly_user_agent()},
            timeout=timeout,
            follow_redirects=False,
        )

        is_redirect = getattr(response, "is_redirect", False) or (
            getattr(response, "status_code", None) in (301, 302, 303, 307, 308)
        )
        if is_redirect:
            headers = getattr(response, "headers", {})
            location = headers.get("location")
            if not location:
                logger.warning(
                    "Scholarly redirect missing Location header from %s", current_url
                )
                return None
            current_url = str(httpx.URL(str(response.url)).join(location))
            current_params = None
            continue

        response.raise_for_status()
        return response

    logger.warning("Scholarly lookup exceeded max redirects from %s", url)
    return None


def _arxiv_title_results(title: str, count: int = 3) -> list[dict]:
    """Resolve a paper title through arXiv's public Atom API."""

    try:
        response = _scholarly_api_get(
            ARXIV_API_URL,
            {
                "search_query": f'ti:"{title}"',
                "start": 0,
                "max_results": max(1, min(int(count), 5)),
            },
        )
        if response is None:
            return []
        root = ET.fromstring(response.text)
    except Exception as exc:
        logger.info("arXiv title lookup failed for %r: %s", title, exc)
        return []

    namespace = {"atom": "http://www.w3.org/2005/Atom"}
    matches: list[dict] = []
    for entry in root.findall("atom:entry", namespace):
        result_title = " ".join(
            (entry.findtext("atom:title", default="", namespaces=namespace) or "").split()
        )
        if not _result_strongly_matches_title(title, {"title": result_title}):
            continue
        entry_id = (entry.findtext("atom:id", default="", namespaces=namespace) or "").strip()
        arxiv_id = entry_id.rstrip("/").rsplit("/", 1)[-1]
        if not arxiv_id:
            continue
        summary = " ".join(
            (entry.findtext("atom:summary", default="", namespaces=namespace) or "").split()
        )
        matches.append({
            "title": result_title,
            "url": f"https://arxiv.org/abs/{arxiv_id}",
            "snippet": summary,
            "source": "arxiv",
        })
    return matches


def _openalex_title_results(title: str, count: int = 3) -> list[dict]:
    """Resolve an exact scholarly title through OpenAlex metadata."""

    try:
        # OpenAlex treats a literal question mark as query syntax and returns
        # HTTP 400 for otherwise valid titles such as "How Far ... GPT-4V?".
        search_title = re.sub(r"[?]+", " ", str(title or "")).strip()
        response = _scholarly_api_get(
            OPENALEX_API_URL,
            {
                "search": search_title,
                "per-page": max(1, min(int(count), 5)),
                "select": (
                    "display_name,doi,primary_location,publication_year,type"
                ),
            },
        )
        if response is None:
            return []
        payload = response.json()
    except Exception as exc:
        logger.info("OpenAlex title lookup failed for %r: %s", title, exc)
        return []

    matches: list[dict] = []
    for item in payload.get("results", []):
        result_title = str(item.get("display_name") or "").strip()
        if not _result_strongly_matches_title(title, {"title": result_title}):
            continue
        location = item.get("primary_location") or {}
        url = str(location.get("landing_page_url") or item.get("doi") or "").strip()
        if url.startswith("http://arxiv.org/"):
            url = "https://" + url[len("http://"):]
        if not url:
            continue
        snippet = "Exact scholarly-title match from OpenAlex metadata."
        venue = str(location.get("raw_source_name") or "").strip()
        year = item.get("publication_year")
        publication_type = str(item.get("type") or "").strip()
        version = str(location.get("version") or "").strip()
        formal_parts: list[str] = []
        if venue:
            formal_parts.append(f"{venue}, {year}" if year else venue)
        elif year:
            formal_parts.append(str(year))
        if publication_type:
            formal_parts.append(f"type: {publication_type}")
        if version:
            formal_parts.append(f"version: {version}")
        if formal_parts:
            snippet += f" Formal publication: {'; '.join(formal_parts)}."
        matches.append({
            "title": result_title,
            "url": url,
            "snippet": snippet,
            "source": "openalex",
        })
    return matches


def _scholarly_title_results(title: str, count: int = 3) -> list[dict]:
    """Retry a noisy scholarly query as a bare title, then use arXiv API.

    The three hops share one wall-clock budget so a slow upstream cannot hold a
    user-facing search open for the sum of every per-request timeout.
    """
    with _scholarly_budget():
        return _scholarly_title_results_inner(title, count)


def _scholarly_title_results_inner(title: str, count: int) -> list[dict]:
    try:
        simplified = searxng_search_api(title, count=max(3, count))
    except Exception as exc:
        logger.info("Simplified scholarly search failed for %r: %s", title, exc)
        simplified = []
    exact = [
        result for result in simplified
        if _result_strongly_matches_title(title, result)
    ]
    if exact:
        return exact[:count]
    openalex = _openalex_title_results(title, count)
    if openalex:
        return openalex
    return _arxiv_title_results(title, count)


def _direct_scholarly_title_results(title: str, count: int = 3) -> list[dict]:
    """Resolve a clear paper title without waiting on generic search providers."""

    # OpenAlex typically resolves titles in under a second and often returns
    # the official arXiv landing page. The arXiv API remains the fallback.
    with _scholarly_budget():
        openalex = _openalex_title_results(title, count)
        if openalex:
            return openalex
        return _arxiv_title_results(title, count)


def _augment_scholarly_results(query: str, results: list[dict], count: int) -> list[dict]:
    """Prepend an exact arXiv match when a scholarly SERP missed its title."""

    current = list(results or [])
    identifier_results = _exact_arxiv_identifier_results(query)
    if identifier_results:
        title = _title_before_explicit_arxiv_identifier(query)
        formal_results: list[dict] = []
        if title:
            formal_results = [
                item
                for item in _openalex_title_results(title, min(count, 3))
                if "arxiv.org/" not in str(item.get("url") or "").lower()
            ]
        exact_urls = {str(item["url"]) for item in identifier_results}
        formal_urls = {str(item.get("url") or "") for item in formal_results}
        return (
            formal_results
            + identifier_results
            + [
                item for item in current
                if str(item.get("url") or "") not in exact_urls | formal_urls
            ]
        )[:count]
    title = _scholarly_title_from_query(query)
    if not title:
        return current
    exact_current = [
        item for item in current
        if _result_strongly_matches_title(title, item)
    ]
    if exact_current:
        exact_ids = {id(item) for item in exact_current}
        return (exact_current + [item for item in current if id(item) not in exact_ids])[:count]
    arxiv_results = _scholarly_title_results(title, min(count, 3))
    if not arxiv_results:
        return current
    seen = {str(item.get("url") or "") for item in arxiv_results}
    return (arxiv_results + [item for item in current if str(item.get("url") or "") not in seen])[:count]


def _subject_first_weather_query(query: str) -> str:
    """Rewrite natural weather questions into the shape SearXNG handles best."""
    text = re.sub(r"\s+", " ", str(query or "")).strip(" ?")
    if not text:
        return text
    if not (set(re.findall(r"[a-z0-9]+", text.lower())) & _WEATHER_QUERY_HINTS):
        return text
    loc_match = re.search(
        r"\b(?:weather|forecast)\s+(?:in|for|at)\s+(.+)$",
        text,
        re.IGNORECASE,
    )
    if not loc_match:
        loc_match = re.search(
            r"\b(?:weather|forecast)\b.*?\b(?:in|for|at)\s+(.+)$",
            text,
            re.IGNORECASE,
        )
    if not loc_match:
        return text
    location = loc_match.group(1).strip(" ?.,")
    timing = ""
    timing_match = re.search(
        r"\b(today|tomorrow|tonight|this\s+week|next\s+week|now|current)\b",
        location,
        re.IGNORECASE,
    )
    if timing_match:
        timing = timing_match.group(1).lower()
        location = (
            location[: timing_match.start()] + location[timing_match.end():]
        ).strip(" ?.,")
    if not location:
        return text
    return re.sub(r"\s+", " ", f"{location} weather forecast {timing}").strip()


def _provider_friendly_query(query: str) -> str:
    """Convert generic question grammar to keyword order without changing its topic."""
    text = _subject_first_weather_query(query)
    match = re.fullmatch(
        r"(?:what|which)\s+(year|date|time)\s+(?:did|does|do|was|were|is|are)\s+(.+)",
        text,
        re.IGNORECASE,
    )
    if match:
        return f"{match.group(2).strip()} {match.group(1).lower()}"
    # Search providers already receive recency separately. Remove a leading
    # conversational request shell so ranking is driven by the subject rather
    # than words such as "any", "latest", and "information".
    cleaned = re.sub(
        r"^(?:can|could|would)\s+you\s+(?:find|search|look\s+up)\s+",
        "",
        text,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"^(?:any\s+)?(?:latest|current|recent)?\s*"
        r"(?:news|info(?:rmation)?|updates?|details?)\s+(?:on|about)\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    if cleaned.strip():
        return cleaned.strip()
    return text


# ----------------------------------------------------------------------
# Unified cache helpers and provider-chain execution
# ----------------------------------------------------------------------
def _search_cache_key(
    provider_query: str,
    count: int,
    time_filter: Optional[str],
    settings: Optional[dict] = None,
) -> str:
    """Build a cache key scoped to query, count, window, provider, fallbacks, backend ID, SafeSearch, and language."""
    cfg = settings if settings is not None else _get_search_settings()
    primary = str(cfg.get("search_provider") or "searxng").strip().lower()
    fallbacks = [fb.lower() for fb in _configured_fallback_list(cfg)]
    chain_str = ",".join(fallbacks)
    active_set = {primary, *fallbacks}
    backend_bits: List[str] = []
    if "searxng" in active_set or "searxng_yep" in active_set:
        s_url = str(cfg.get("search_url") or "").strip().rstrip("/")
        if s_url:
            backend_bits.append(f"sx={s_url}")
    if "google_pse" in active_set:
        cx = str(cfg.get("google_pse_cx") or "").strip()
        if cx:
            backend_bits.append(f"cx={cx}")
    backend_str = ";".join(backend_bits)
    safesearch = _get_safesearch_level()
    lang = detect_query_language(provider_query)
    return generate_cache_key(
        f"{provider_query}|{count}|{time_filter}|{primary}|{chain_str}|{backend_str}|{safesearch}|{lang}"
    )


def _rank_results_compat(query: str, results: List[dict], time_filter: Optional[str]) -> List[dict]:
    """Call ``rank_search_results`` while supporting 2-arg test monkeypatches."""
    try:
        return rank_search_results(query, results, time_filter=time_filter)
    except TypeError:
        return rank_search_results(query, results)


def _read_search_cache(cache_key: str, provider_query: str, count: int, time_filter: Optional[str]) -> Optional[List[dict]]:
    cache_file = SEARCH_CACHE_DIR / f"{cache_key}.cache"
    if not cache_file.exists():
        return None
    try:
        with open(cache_file, "r", encoding="utf-8") as f:
            cached_data = json.load(f)
        expiry_raw = cached_data.get("expiry")
        expiry = datetime.fromisoformat(expiry_raw) if expiry_raw else None
        if expiry and datetime.now() < expiry:
            results = cached_data.get("data") or []
            results = _filter_low_relevance_results(provider_query, results)
            if results:
                results = _rank_results_compat(provider_query, results, time_filter)
                results = _augment_scholarly_results(provider_query, results, count)
                return results
            logger.info(
                "Search cache hit for %r became empty after relevance filtering; refetching",
                provider_query,
            )
        cache_file.unlink(missing_ok=True)
        search_cache_index.pop(cache_key, None)
    except Exception as e:
        logger.warning(f"Failed to read search cache for {provider_query}: {e}")
        cache_file.unlink(missing_ok=True)
        search_cache_index.pop(cache_key, None)
    return None


def _write_search_cache(
    cache_key: str,
    original_query: str,
    provider_query: str,
    results: List[dict],
    time_filter: Optional[str],
) -> None:
    cache_file = SEARCH_CACHE_DIR / f"{cache_key}.cache"
    try:
        from core.atomic_io import atomic_write_json
        ttl = _cache_duration_for_query(original_query, time_filter=time_filter)
        now_local = datetime.now()
        cache_data = {
            "query": original_query,
            "provider_query": provider_query,
            "timestamp": now_local.isoformat(),
            "expiry": (now_local + ttl).isoformat(),
            "data": results,
        }
        atomic_write_json(str(cache_file), cache_data)
        search_cache_index[cache_key] = now_local
        # Sweep entries older than 1h whose explicit JSON expiry has passed
        # (cleanup_cache preserves longer-lived 2h/6h/24h entries until expiry).
        cleanup_cache(SEARCH_CACHE_DIR, search_cache_index, timedelta(hours=1))
    except Exception as e:
        logger.warning(f"Failed to write search cache for {provider_query}: {e}")


def _count_in_window_dated(results: List[dict], time_filter: Optional[str]) -> int:
    """Count rows with a true publication date (not HN discussion/modified date) inside ``time_filter``."""
    if not time_filter:
        return 0
    return sum(
        1 for r in results
        if (r.get("date_kind") or "published") == "published"
        and is_within_time_window(r.get("published_date") or r.get("age"), time_filter) is True
    )


def _execute_provider_chain(
    provider_chain: List[str],
    provider_query: str,
    count: int,
    time_filter: Optional[str],
    *,
    allow_freshness_supplement: bool = True,
) -> Tuple[List[dict], str, str, Dict[str, str], List[dict]]:
    """Run ``provider_chain`` with circuit-breaker checks, relevance fallback,
    soft-miss RRF freshness supplementation, and empty-result query relaxation.

    Returns ``(results, effective_query, winning_provider, provider_attempts, attempt_records)``.
    """
    provider_attempts: Dict[str, str] = {}
    attempt_records: List[dict] = []
    low_confidence_fallback: Optional[Tuple[str, List[dict]]] = None
    winning_provider = provider_chain[0] if provider_chain else ""
    results: List[dict] = []

    def _probe(provider_name: str, q: str, label_suffix: str = "") -> Tuple[List[dict], List[dict], str]:
        """Return ``(relevant, scoped, status_str)`` for a single provider call."""
        key = f"{provider_name}{label_suffix}"
        if is_provider_cooled_down(provider_name):
            provider_attempts[key] = "cooldown"
            attempt_records.append({"provider": provider_name, "state": "cooldown", **({"stage": label_suffix.lstrip(":")} if label_suffix else {})})
            return [], [], "cooldown"

        last_err = None
        for attempt in range(2):
            clear_last_provider_outcome()
            try:
                raw = _call_provider(provider_name, q, count, time_filter)
                outcome = get_last_provider_outcome()
                relevant, scoped = _split_relevance_results(
                    q, raw, allow_cross_lingual_keep=(label_suffix != ":freshness"),
                )
                if relevant:
                    provider_attempts[key] = f"ok ({len(relevant)})"
                    attempt_records.append({"provider": provider_name, "state": "ok", **({"stage": label_suffix.lstrip(":")} if label_suffix else {})})
                    return relevant, scoped, "ok"
                if scoped:
                    if label_suffix != ":freshness" and len(set(_meaningful_query_terms(q))) < 2:
                        provider_attempts[key] = f"ok ({len(scoped)})"
                        attempt_records.append({"provider": provider_name, "state": "ok", **({"stage": label_suffix.lstrip(":")} if label_suffix else {})})
                        return scoped, scoped, "ok"
                    provider_attempts[key] = f"low_relevance ({len(scoped)})"
                    attempt_records.append({"provider": provider_name, "state": "low_relevance", **({"stage": label_suffix.lstrip(":")} if label_suffix else {})})
                    return [], scoped, "low_relevance"
                status = (outcome or {}).get("status") if outcome and outcome.get("provider") == provider_name else "empty"
                if status in {"rate_limited", "captcha", "auth_error", "quota_exhausted", "http_error", "parse_error", "network_error"}:
                    err_detail = (outcome or {}).get("error") or status
                    provider_attempts[key] = f"{status}: {err_detail}" if err_detail != status else status
                    attempt_records.append({"provider": provider_name, "state": status, **({"stage": label_suffix.lstrip(":")} if label_suffix else {})})
                    return [], [], status
                provider_attempts[key] = "empty"
                attempt_records.append({"provider": provider_name, "state": "empty", **({"stage": label_suffix.lstrip(":")} if label_suffix else {})})
                return [], [], "empty"
            except (NetworkError, httpx.RequestError) as e:
                last_err = e
                error_logger.error(f"{provider_name} search error (attempt {attempt + 1}): {e}")
                if attempt == 0 and not label_suffix:
                    continue
            except (ParseError, RateLimitError) as e:
                last_err = e
                error_logger.error(f"{provider_name} search error: {e}")
                state = "rate_limited" if isinstance(e, RateLimitError) else "error"
                provider_attempts[key] = f"{state}: {e}"
                attempt_records.append({"provider": provider_name, "state": state, **({"stage": label_suffix.lstrip(":")} if label_suffix else {})})
                return [], [], state
            except Exception as e:
                last_err = e
                error_logger.error(f"Unexpected error during {provider_name} search (attempt {attempt + 1}): {e}")
                if attempt == 0 and not label_suffix:
                    continue
                break

        provider_attempts[key] = f"error: {last_err}"
        attempt_records.append({"provider": provider_name, "state": "failed", **({"stage": label_suffix.lstrip(":")} if label_suffix else {})})
        return [], [], "error"

    winning_idx = -1
    for idx, provider_name in enumerate(provider_chain):
        logger.info(f"Attempting {provider_name} search for: {provider_query}")
        relevant, scoped, _status = _probe(provider_name, provider_query)
        if relevant:
            results = relevant
            winning_provider = provider_name
            winning_idx = idx
            logger.info(f"{provider_name} search succeeded with {len(results)} results")
            break
        if scoped and low_confidence_fallback is None:
            low_confidence_fallback = (provider_name, scoped)

    # Soft-miss freshness supplementation: when a recency window is active and
    # the winning provider returned too few dated in-window results, query ONE
    # additional configured non-cooled provider and fuse via RRF.
    if (
        allow_freshness_supplement
        and results
        and time_filter in ("day", "week", "month")
        and winning_idx >= 0
        and (_count_in_window_dated(results, time_filter) < 2 or len(results) < min(3, count))
    ):
        for secondary in provider_chain[winning_idx + 1:]:
            if is_provider_cooled_down(secondary):
                continue
            logger.info(
                "Freshness soft-miss on %s (%d dated in %s); supplementing with %s",
                winning_provider,
                _count_in_window_dated(results, time_filter),
                time_filter,
                secondary,
            )
            sec_rel, _sec_scoped, _ = _probe(secondary, provider_query, ":freshness")
            if sec_rel:
                results = rrf_merge_results(
                    [results, sec_rel],
                    limit=max(count, min(10, len(results) + len(sec_rel))),
                )
                winning_provider = f"{winning_provider}+{secondary}"
            break

    # If no provider had high-confidence overlap, keep the first in-scope batch
    # before broadening the query (preserves conservative heuristic back-compat).
    if not results and low_confidence_fallback is not None:
        winning_provider, results = low_confidence_fallback

    effective_query = provider_query
    if not results:
        for relaxed_query in _empty_result_query_relaxations(provider_query):
            logger.info(
                "Exact search returned no evidence for %r; retrying broadened query %r",
                provider_query, relaxed_query,
            )
            relaxed_fallback: Optional[Tuple[str, List[dict]]] = None
            for provider_name in provider_chain:
                relevant, scoped, _ = _probe(provider_name, relaxed_query, ":relaxed")
                if relevant:
                    results = relevant
                    winning_provider = provider_name
                    effective_query = relaxed_query
                    break
                if scoped and relaxed_fallback is None:
                    relaxed_fallback = (provider_name, scoped)
            if not results and relaxed_fallback is not None:
                winning_provider, results = relaxed_fallback
                effective_query = relaxed_query
            if results:
                break

    return results, effective_query, winning_provider, provider_attempts, attempt_records


# ----------------------------------------------------------------------
# Unified search with caching and retry
# ----------------------------------------------------------------------
def searxng_search_results(query: str, count: int = 10, time_filter: str = None) -> list[dict]:
    """Perform a web search using configured provider with caching and retry."""
    provider_query = _provider_friendly_query(query)
    settings = _get_search_settings()
    search_provider = settings.get("search_provider", "searxng")
    if search_provider == "disabled":
        logger.info("Search is disabled via admin settings")
        _last_search_state.set("disabled")
        return []

    result_count = _get_result_count()
    # Use configured count if caller used default
    if count == 10:
        count = result_count

    # A named scholarly work has a deterministic metadata path. Resolve that
    # first instead of spending the full tool deadline retrying generic search
    # providers; the returned official URL lets the agent proceed to PDF tools.
    scholarly_title = _scholarly_title_from_query(provider_query)
    if scholarly_title and not time_filter:
        direct_results = [
            result for result in _direct_scholarly_title_results(scholarly_title, count)
            if _result_matches_site_scope(provider_query, result)
        ]
        if direct_results:
            _record_query(provider_query, True, cache_hit=False)
            _last_search_state.set("ok")
            return direct_results[:count]

    cache_key = _search_cache_key(provider_query, count, time_filter, settings)
    cached = _read_search_cache(cache_key, provider_query, count, time_filter)
    if cached is not None:
        logger.debug(f"Search cache hit for query: {query}")
        _record_query(query, True, cache_hit=True)
        _last_search_state.set("ok")
        return cached

    logger.debug(f"Search cache miss for query: {query}")

    provider_chain = _build_provider_chain(search_provider)
    results, provider_query, _winner, provider_attempts, _records = _execute_provider_chain(
        provider_chain, provider_query, count, time_filter,
    )

    if results:
        results = _rank_results_compat(provider_query, results, time_filter)
    results = _augment_scholarly_results(provider_query, results, count)

    success = bool(results)
    _last_search_state.set("ok" if success else _classify_provider_attempts_state(provider_attempts))
    _record_query(provider_query, success, cache_hit=False)

    if success:
        _write_search_cache(cache_key, query, provider_query, results, time_filter)
    else:
        logger.error(f"All search providers failed for query: {provider_query}")

    return results


# ----------------------------------------------------------------------
# Cache invalidation
# ----------------------------------------------------------------------
def invalidate_search_cache(query: Optional[str] = None) -> None:
    """Invalidate cached search results. None clears all, otherwise just the given query."""
    if query is None:
        for file in SEARCH_CACHE_DIR.glob("*.cache"):
            try:
                file.unlink(missing_ok=True)
            except Exception as e:
                error_logger.warning(f"Failed to delete cache file {file}: {e}")
        search_cache_index.clear()
        logger.info("All search cache entries have been cleared.")
    else:
        count = _get_result_count()
        settings = _get_search_settings()
        candidate_keys = {
            _search_cache_key(query, count, None, settings),
            _search_cache_key(_provider_friendly_query(query), count, None, settings),
            # Legacy unscoped key format kept so pre-existing cache files invalidate cleanly.
            generate_cache_key(f"{query}|{count}|None"),
        }
        removed = False
        for cache_key in candidate_keys:
            cache_file = SEARCH_CACHE_DIR / f"{cache_key}.cache"
            if cache_file.exists():
                try:
                    cache_file.unlink(missing_ok=True)
                    search_cache_index.pop(cache_key, None)
                    removed = True
                except Exception as e:
                    error_logger.warning(f"Failed to delete cache file for query '{query}': {e}")
        if removed:
            logger.info(f"Cache entry for query '{query}' has been invalidated.")
        else:
            logger.info(f"No cache entry found for query '{query}'.")


# ----------------------------------------------------------------------
# Comprehensive web search (with advanced filtering)
# ----------------------------------------------------------------------
def comprehensive_web_search(
    query: str,
    max_pages: int = 3,
    max_workers: int = 4,
    time_filter: str = None,
    domain_whitelist: Optional[Set[str]] = None,
    domain_blacklist: Optional[Set[str]] = None,
    content_type: Optional[str] = None,
    language: Optional[str] = None,
    min_content_length: int = 0,
    return_sources: bool = False,
    status: Optional[dict] = None,
    citation_registry=None,
):
    """Perform comprehensive web search with SERP caching, optional content fetching, and filtering."""
    provider_query = _provider_friendly_query(query)
    logger.info(f"Starting comprehensive search for: {provider_query}")
    if time_filter:
        logger.info(f"Applying time filter: {time_filter}")

    settings = _get_search_settings()
    search_provider = settings.get("search_provider", "searxng")
    result_count = _get_result_count()
    report = status if status is not None else {}
    report.update(
        state="empty",
        provider=search_provider,
        fallback=False,
        attempts=[],
        results=0,
        pages_read=0,
        pages_failed=0,
    )

    def finish(context, sources, state):
        report["state"] = state
        report["results"] = len(sources)
        report["pages_read"] = sum(s.get("read_status") == "read" for s in sources)
        report["pages_failed"] = sum(s.get("read_status") == "failed" for s in sources)
        report.pop("serp", None)
        from src.assistant_preferences import record_search_report
        record_search_report(report)
        return (context, sources) if return_sources else context

    if search_provider == "disabled":
        logger.info("Search is disabled via admin settings")
        msg = "Web search is disabled by the administrator."
        return finish(msg, [], "disabled")

    fetch_count = max(result_count, max_pages) if max_pages > 0 else max(result_count, 8)
    provider_chain = _build_provider_chain(search_provider)
    cache_key = _search_cache_key(provider_query, fetch_count, time_filter, settings)
    cached_results = _read_search_cache(cache_key, provider_query, fetch_count, time_filter)

    refused_engines.set({})
    provider_attempts: Dict[str, str] = {}
    if cached_results is not None:
        search_results = [dict(item) for item in cached_results]
        report["provider"] = str(search_results[0].get("provider") or search_provider)
        report["cache_hit"] = True
        report["attempts"] = [{"provider": report["provider"], "state": "ok", "stage": "cache"}]
        _record_query(query, True, cache_hit=True)
    else:
        search_results, provider_query, winning_provider, provider_attempts, attempt_records = (
            _execute_provider_chain(provider_chain, provider_query, fetch_count, time_filter)
        )
        report["attempts"] = attempt_records
        if search_results:
            report["provider"] = winning_provider
            primary_name = provider_chain[0] if provider_chain else search_provider
            report["fallback"] = winning_provider != primary_name and not winning_provider.startswith(f"{primary_name}+")
            search_results = _rank_results_compat(provider_query, search_results, time_filter)
        search_results = _augment_scholarly_results(provider_query, search_results, fetch_count)
        _record_query(provider_query, bool(search_results), cache_hit=False)
        if search_results:
            _write_search_cache(cache_key, query, provider_query, search_results, time_filter)

    if not search_results:
        tally = ", ".join(f"{p}:{r}" for p, r in provider_attempts.items()) or "no providers configured"
        refused = refused_engines.get()
        if refused:
            reasons = ", ".join(f"{name}: {reason}" for name, reason in sorted(refused.items()))
            msg = (
                f"No search results: some search engines refused the request ({reasons}). "
                "So this does not mean there is nothing to find. Tell the user that in one short line. "
                "If you answer from memory, say that you could not check it. "
                "It often works again after a while. To use another search provider: "
                "[Open Web Search settings](#settings-search--web-search)"
            )
            return finish(msg, [], "rate_limited")
        empty_state = _classify_provider_attempts_state(provider_attempts)
        if empty_state == "rate_limited":
            msg = (
                f"Web search was rate-limited or challenged across providers. Tried: {tally}. "
                "Try again shortly or configure another provider in Settings."
            )
            logger.warning(msg)
            return finish(msg, [], "rate_limited")
        if empty_state == "failed":
            msg = f"Web search failed — all providers errored or returned empty. Tried: {tally}"
            logger.warning(msg)
            return finish(msg, [], "failed")
        msg = (
            f"No search results found. Tried: {tally}. "
            "All providers returned empty — possibly a niche query or strict date window; "
            "rephrasing with fewer or English keywords may help."
        )
        logger.warning(msg)
        return finish(msg, [], "empty")

    # Persist the ranked SERP immediately so callers that hit a timeout during
    # page downloading can return metadata without re-querying providers.
    report["serp"] = [dict(item) for item in search_results]

    # URL filter helper
    def url_passes_filters(url: str) -> bool:
        try:
            netloc = urlparse(url).netloc.lower()
        except Exception:
            return False
        if domain_whitelist is not None and netloc not in domain_whitelist:
            return False
        if domain_blacklist is not None and netloc in domain_blacklist:
            return False
        if content_type:
            ct = content_type.lower()
            if ct == "article":
                if not any(k in url.lower() for k in ("article", "blog", "news", "post")):
                    return False
            elif ct == "forum":
                if not any(k in url.lower() for k in ("forum", "discussion", "thread", "topic")):
                    return False
            elif ct == "academic":
                if not any(k in url.lower() for k in ("pdf", "doi", "scholar", "arxiv", "journal", "research")):
                    return False
        if language:
            lang_pat = language.lower()
            if not (f"/{lang_pat}/" in url.lower() or f"?lang={lang_pat}" in url.lower() or f"&lang={lang_pat}" in url.lower()):
                return False
        return True

    eligible_results = [r for r in search_results if r.get("url") and url_passes_filters(r["url"])]
    if not eligible_results:
        logger.warning("All URLs filtered out by advanced criteria")
        msg = "No suitable results after applying filters."
        return finish(msg, [], "empty")

    # Build sources list for the frontend (before content fetching)
    _source_list = []
    for r in search_results:
        url = r.get("url", "")
        if not url:
            continue
        pub = r.get("published_date") or r.get("age") or ""
        _source_list.append({
            "url": url,
            "title": r.get("title", ""),
            "read_status": "snippet",
            "snippet_available": bool(r.get("snippet")),
            **({"published_date": pub} if pub else {}),
        })

    from src.assistant_preferences import source_registry
    registry = citation_registry or source_registry()
    _url_index = {
        r["url"]: registry.number(r["url"]) if registry else i
        for i, r in enumerate(search_results, 1)
        if r.get("url")
    }
    for source in _source_list:
        source["citation"] = _url_index[source["url"]]

    result_by_url = {r["url"]: r for r in search_results if r.get("url")}
    source_by_url = {s["url"]: s for s in _source_list}
    fetched_content: List[dict] = []

    if max_pages > 0:
        top_candidates = [r["url"] for r in eligible_results[:max_pages]]
        backfill_urls = [r["url"] for r in eligible_results[max_pages:]]

        # Skip redundant HTTP fetches when a provider (e.g. Exa MCP) already
        # supplied substantial highlight excerpts (>= 600 chars).
        urls_to_fetch: List[str] = []
        for url in top_candidates:
            row = result_by_url.get(url) or {}
            highlights = str(row.get("highlights") or "").strip()
            if len(highlights) >= 600 and len(highlights) >= min_content_length:
                pub = row.get("published_date") or row.get("age") or ""
                fetched_content.append({
                    "url": url,
                    "title": row.get("title", ""),
                    "content": highlights,
                    "published_date": pub,
                    "date_kind": row.get("date_kind") or "published",
                    "extraction_method": "provider_highlights",
                    "source_index": _url_index.get(url),
                    "success": True,
                })
                source_by_url[url]["read_status"] = "read"
                source_by_url[url]["retrieval_method"] = "provider_highlights"
                source_by_url[url]["partial"] = True
            else:
                urls_to_fetch.append(url)

        def fetch_pages(executor, urls):
            future_to_url = {
                executor.submit(fetch_webpage_content, url, 8, retry_attempt=0): url
                for url in urls
            }
            for future in as_completed(future_to_url):
                url = future_to_url[future]
                source_by_url[url]["read_status"] = "failed"
                try:
                    result = future.result()
                    if result["success"] and result["content"] and len(result["content"]) >= min_content_length:
                        result["source_index"] = _url_index.get(url)
                        page_pub = str(result.get("published_date") or "").strip()
                        page_mod = str(result.get("modified_date") or "").strip()
                        row = result_by_url.get(url)
                        if page_pub:
                            result["date_kind"] = "published"
                            upgraded_from_non_pub = (
                                row is not None and row.get("date_kind") in {"discussed", "modified"}
                            )
                            if row is not None and (
                                not (row.get("published_date") or row.get("age"))
                                or upgraded_from_non_pub
                            ):
                                row["published_date"] = page_pub
                                row["age"] = page_pub
                                row.pop("date_kind", None)
                            if not source_by_url[url].get("published_date") or upgraded_from_non_pub:
                                source_by_url[url]["published_date"] = page_pub
                        elif row is not None and (row.get("published_date") or row.get("age")):
                            result["published_date"] = row.get("published_date") or row.get("age")
                            result["date_kind"] = row.get("date_kind") or "published"
                        elif page_mod:
                            result["modified_date"] = page_mod
                            result["date_kind"] = "modified"
                            if row is not None and not row.get("modified_date"):
                                row["modified_date"] = page_mod
                                row["date_kind"] = "modified"
                        fetched_content.append(result)
                        source_by_url[url]["read_status"] = "read"
                        source_by_url[url]["retrieval_method"] = result.get("extraction_method", "http")
                        source_by_url[url]["partial"] = bool(result.get("truncated") or len(result["content"]) > 3000)
                    else:
                        error = str(result.get("error") or "").lower()
                        source_by_url[url]["failure_reason"] = (
                            "access_restricted" if result.get("error_kind") == "access_challenge" or any(code in error for code in ("http 401", "http 403", "http 429"))
                            else "timeout" if "timeout" in error or "timed out" in error
                            else "unavailable"
                        )
                except Exception as e:
                    logger.error(f"Exception while fetching {url}: {str(e)}")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            if urls_to_fetch:
                fetch_pages(executor, urls_to_fetch)
            missing = len(top_candidates) - len(fetched_content)
            if missing > 0 and backfill_urls:
                fetch_pages(executor, backfill_urls[:missing])

            if not fetched_content:
                primary_used = str(report["provider"]).split("+", 1)[0]
                recovery_providers = [primary_used] + [
                    p for p in provider_chain if p != primary_used and not is_provider_cooled_down(p)
                ][:1]
                for provider_name in recovery_providers:
                    if is_provider_cooled_down(provider_name):
                        continue
                    try:
                        extra = _call_provider(provider_name, provider_query, min(10, max(8, fetch_count * 2)), time_filter)
                        extra = _rank_results_compat(
                            provider_query,
                            _filter_low_relevance_results(provider_query, extra),
                            time_filter,
                        )
                    except Exception:
                        report["attempts"].append({"provider": provider_name, "state": "failed", "stage": "readable_sources"})
                        continue
                    added = []
                    for result in extra:
                        url = result.get("url")
                        if not url or url in source_by_url or not url_passes_filters(url):
                            continue
                        search_results.append(result)
                        result_by_url[url] = result
                        citation = registry.number(url) if registry else len(_source_list) + 1
                        _url_index[url] = citation
                        pub = result.get("published_date") or result.get("age") or ""
                        source = {
                            "url": url,
                            "title": result.get("title", ""),
                            "citation": citation,
                            "read_status": "snippet",
                            "snippet_available": bool(result.get("snippet")),
                            **({"published_date": pub} if pub else {}),
                        }
                        _source_list.append(source)
                        source_by_url[url] = source
                        added.append(url)
                        if len(added) >= max_pages:
                            break
                    if added:
                        fetch_pages(executor, added)
                    report["attempts"].append({"provider": provider_name, "state": "ok" if fetched_content else "empty", "stage": "readable_sources"})
                    if fetched_content:
                        report["retrieval_recovery"] = True
                        break

    logger.info(f"Successfully fetched content from {len(fetched_content)} pages")

    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    snippet_cap = 1000 if max_pages == 0 else 500
    failed_count = sum(1 for s in _source_list if s.get("read_status") == "failed")
    status_bits = [f"Provider: {report['provider']}"]
    if time_filter:
        status_bits.append(f"Time filter: {time_filter}")
    status_bits.append(f"Searched {len(search_results)} results, fetched {len(fetched_content)} pages")
    if failed_count:
        status_bits.append(f"{failed_count} unreadable")

    output_parts = [
        "=" * 70,
        "WEB SEARCH RESULTS AND FETCHED CONTENT" if fetched_content else "WEB SEARCH RESULTS",
        f"Search date: {today_utc} (UTC)",
        f"Query: {provider_query}",
        " | ".join(status_bits),
        "=" * 70,
        "",
        "SEARCH RESULTS SUMMARY:",
    ]
    if not fetched_content:
        output_parts.append(
            "Only search snippets are available. No page text was retrieved; "
            "do not claim to have read the articles or verified details beyond these snippets."
        )
    output_parts.append("-" * 50)
    for i, result in enumerate(search_results, 1):
        url = result.get("url", "")
        idx = _url_index.get(url, i)
        read_state = (source_by_url.get(url) or {}).get("read_status", "snippet")
        state_tag = f" [{read_state}]" if read_state in {"read", "failed"} else ""
        output_parts.append(f"\n[{idx}] {result.get('title', '')}{state_tag}")
        output_parts.append(f"    URL: {url}")
        raw_date = result.get("published_date") or result.get("age") or result.get("modified_date")
        if raw_date:
            date_lbl = format_published_label(str(raw_date))
            if date_lbl:
                kind = result.get("date_kind") or ("modified" if not (result.get("published_date") or result.get("age")) else "published")
                output_parts.append(f"    {date_label_for_kind(kind)}: {date_lbl}")
        snippet_text = str(result.get("snippet") or "").strip()
        if snippet_text:
            if len(snippet_text) > snippet_cap:
                snippet_text = snippet_text[:snippet_cap].rstrip() + "..."
            output_parts.append(f"    Snippet: {snippet_text}")

    if fetched_content:
        output_parts.append("\n" + "=" * 70)
        output_parts.append("FETCHED PAGE CONTENT:")
        output_parts.append("-" * 50)

        fetched_content.sort(key=lambda c: c.get("source_index") or len(search_results) + 1)
        for content in fetched_content:
            _idx = content.get("source_index")
            _label = f"[CONTENT {_idx}]" if _idx else "[CONTENT]"
            output_parts.append(f"\n{_label} From: {content['url']}")
            output_parts.append(f"Title: {content['title']}")
            c_date = content.get("published_date") or content.get("modified_date")
            if c_date:
                c_lbl = format_published_label(str(c_date))
                if c_lbl:
                    c_kind = content.get("date_kind") or ("modified" if not content.get("published_date") else "published")
                    output_parts.append(f"{date_label_for_kind(c_kind)}: {c_lbl}")
            output_parts.append("-" * 30)
            output_parts.append(search_excerpt(content["content"], provider_query, 3000))
            output_parts.append("")

    output_parts.append("=" * 70)
    output_parts.append("END OF WEB SEARCH RESULTS")
    output_parts.append("=" * 70)

    instructions = (
        "\n\nIMPORTANT INSTRUCTIONS:\n"
        "1. Use the above web search results and fetched content to answer the user's question.\n"
        "2. Prioritize FETCHED PAGE CONTENT over short snippets; use web_fetch for unread URLs if needed.\n"
        "3. Check each source's Published date against Search date for time-sensitive questions and state clearly when evidence is older or undated.\n"
        "4. Cross-reference multiple primary sources when possible and cite sources with their [n] numbers or URLs.\n"
        "5. Be explicit if the search results do not contain sufficient evidence."
    )
    output_parts.append(instructions)

    result_text = "\n".join(output_parts)
    return finish(result_text, _source_list, "ok")
