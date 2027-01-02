"""Search provider implementations: SearXNG, Brave, DuckDuckGo, Google PSE, Tavily, Serper, You.com, Exa MCP, Bing News RSS, HN Algolia."""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from contextvars import ContextVar
from typing import Dict, List, Optional
from urllib.parse import parse_qs, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from src import local_server
from src.constants import REQUEST_TIMEOUT, SEARXNG_INSTANCE, WEB_FETCH_USER_AGENT
from src.search_intent import detect_query_language, fold_accents
from .analytics import RateLimitError, error_logger
from .ranking import (
    extract_leading_snippet_date,
    is_within_time_window,
    normalize_published_date,
)

logger = logging.getLogger(__name__)

# Engines that refused a SearXNG search in this request, with the reason they gave.
refused_engines: ContextVar[dict | None] = ContextVar("refused_engines", default=None)

# Provider registry — maps setting value to (label, needs_key, needs_url)
PROVIDER_INFO = {
    "searxng":       ("SearXNG",               False, True),
    "brave":         ("Brave Search",          True,  False),
    "duckduckgo":    ("DuckDuckGo",            False, False),
    "google_pse":    ("Google PSE",            True,  False),
    "tavily":        ("Tavily",                True,  False),
    "serper":        ("Serper",                True,  False),
    # Keyless by default (free agent search); optional YDC_API_KEY upgrades
    # to the keyed Search API. needs_key stays False so fresh installs work.
    "you_com":       ("You.com",               False, False),
    # Keyless external free providers — opt-in via primary or search_fallback_chain
    # so default self-hosted SearXNG deployments retain their privacy boundary.
    "exa_mcp":       ("Exa Search (free)",     False, False),
    "bing_news_rss": ("Bing News RSS (free)",  False, False),
    "hn_algolia":    ("Hacker News (free)",    False, False),
    "disabled":      ("Disabled",              False, False),
}

_KEYLESS_PROVIDERS = frozenset({
    "searxng", "searxng_yep", "duckduckgo", "you_com",
    "exa_mcp", "bing_news_rss", "hn_algolia",
})
_KEYED_PROVIDERS = frozenset({"brave", "google_pse", "tavily", "serper"})


# ── In-memory per-provider circuit breaker & outcome tracking ──

_health_lock = threading.Lock()
_provider_health: Dict[str, dict] = {}
_last_provider_outcome: ContextVar[Optional[dict]] = ContextVar(
    "odysseus_last_provider_outcome", default=None,
)

_RETRYABLE_STATUSES = frozenset({"network_error"})


def _parse_retry_after(response: Optional[httpx.Response]) -> Optional[float]:
    """Parse numeric Retry-After seconds when returned by an upstream 429."""
    if response is None:
        return None
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = str(headers.get("retry-after") or headers.get("Retry-After") or "").strip()
    if not raw:
        return None
    try:
        secs = float(raw)
        if secs > 0:
            return min(max(secs, 30.0), 900.0)
    except ValueError:
        return None
    return None


_SECRET_PARAM_RE = re.compile(
    r"([?&](?:key|api_key|apikey|token|access_token|secret)=)[^&\s'\"]+",
    re.I,
)


def _sanitize_provider_error(error: str) -> str:
    """Strip query-string credential parameters from non-secret error messages."""
    text = str(error or "").strip()
    if not text:
        return ""
    return _SECRET_PARAM_RE.sub(r"\1REDACTED", text)[:200]


def _record_provider_outcome(
    provider: str,
    status: str,
    *,
    error: str = "",
    retry_after_s: Optional[float] = None,
    count: int = 0,
) -> None:
    """Update thread-local outcome and in-memory circuit-breaker state."""
    safe_error = _sanitize_provider_error(error)
    now = time.monotonic()
    outcome = {
        "provider": provider,
        "status": status,
        "error": safe_error,
        "count": count,
        "retryable": status in _RETRYABLE_STATUSES,
    }
    _last_provider_outcome.set(outcome)

    with _health_lock:
        entry = _provider_health.get(provider) or {
            "status": "ok",
            "streak": 0,
            "cooldown_until": 0.0,
            "last_error": "",
            "updated_at": now,
        }
        entry["status"] = status
        entry["updated_at"] = now
        if status == "ok":
            entry["streak"] = 0
            entry["cooldown_until"] = 0.0
            entry["last_error"] = ""
        elif status == "empty":
            # A legitimate empty SERP is not an outage.
            entry["streak"] = 0
            entry["last_error"] = ""
        elif status == "rate_limited":
            streak = int(entry.get("streak", 0)) + 1
            entry["streak"] = streak
            cooldown = retry_after_s if retry_after_s is not None else 60.0 * (3 ** min(streak - 1, 2))
            entry["cooldown_until"] = max(entry.get("cooldown_until", 0.0), now + cooldown)
            entry["last_error"] = safe_error or "rate_limited"
        elif status == "captcha":
            entry["streak"] = int(entry.get("streak", 0)) + 1
            entry["cooldown_until"] = max(entry.get("cooldown_until", 0.0), now + 600.0)
            entry["last_error"] = safe_error or "captcha"
        elif status in {"auth_error", "quota_exhausted"}:
            entry["streak"] = int(entry.get("streak", 0)) + 1
            # Treat HTTP 403 more gently than 401/402 because upstream WAF blocks
            # or newly enabled APIs can recover quickly; saving settings also
            # clears all cooldowns immediately.
            cooldown = 300.0 if (status == "auth_error" and "403" in safe_error) else 1800.0
            entry["cooldown_until"] = max(entry.get("cooldown_until", 0.0), now + cooldown)
            entry["last_error"] = safe_error or status
        elif status in {"network_error", "http_error", "parse_error"}:
            streak = int(entry.get("streak", 0)) + 1
            entry["streak"] = streak
            entry["last_error"] = safe_error or status
            if streak >= 2:
                entry["cooldown_until"] = max(entry.get("cooldown_until", 0.0), now + 60.0)
        _provider_health[provider] = entry


def clear_last_provider_outcome() -> None:
    _last_provider_outcome.set(None)


def get_last_provider_outcome() -> Optional[dict]:
    return _last_provider_outcome.get()


def provider_cooldown_remaining(provider: str) -> float:
    """Return remaining cooldown seconds for ``provider`` (0.0 if ready)."""
    now = time.monotonic()
    with _health_lock:
        entry = _provider_health.get(provider)
        if not entry:
            return 0.0
        remaining = float(entry.get("cooldown_until", 0.0)) - now
        return remaining if remaining > 0 else 0.0


def is_provider_cooled_down(provider: str) -> bool:
    return provider_cooldown_remaining(provider) > 0.0


def get_provider_health() -> Dict[str, dict]:
    """Return a non-secret snapshot of per-provider health and active cooldowns."""
    now = time.monotonic()
    snapshot: Dict[str, dict] = {}
    with _health_lock:
        for name, entry in _provider_health.items():
            rem = max(0.0, float(entry.get("cooldown_until", 0.0)) - now)
            snapshot[name] = {
                "status": entry.get("status", "ok"),
                "streak": int(entry.get("streak", 0)),
                "cooldown_remaining_s": round(rem, 1),
                "last_error": str(entry.get("last_error") or ""),
            }
    return snapshot


def reset_provider_health(provider: Optional[str] = None) -> None:
    """Clear in-memory cooldown state (all providers or one)."""
    with _health_lock:
        if provider is None:
            _provider_health.clear()
        else:
            _provider_health.pop(provider, None)
    _last_provider_outcome.set(None)


def _classify_http_status(status_code: int) -> str:
    if status_code == 429:
        return "rate_limited"
    if status_code in (401, 403):
        return "auth_error"
    if status_code == 402:
        return "quota_exhausted"
    return "http_error"


def _attach_normalized_date(
    row: dict,
    *candidates: Optional[str],
    snippet_fallback: bool = False,
    date_kind: str = "published",
) -> dict:
    """Populate validated ``published_date`` and ``age`` consistently on a result dict.

    Rejected (e.g. far-future spoofed) or unparseable candidates are dropped
    instead of echoed verbatim as publication dates.
    """
    normalized = ""
    for candidate in candidates:
        if not candidate or not isinstance(candidate, str):
            continue
        cleaned = candidate.strip()
        if not cleaned:
            continue
        norm = normalize_published_date(cleaned)
        if norm:
            normalized = norm
            break
    if not normalized and snippet_fallback:
        normalized = extract_leading_snippet_date(row.get("snippet"))
    row["published_date"] = normalized or None
    row["age"] = normalized
    if normalized and date_kind and date_kind != "published":
        row["date_kind"] = date_kind
    return row


# ── Settings helpers ──

def _get_search_settings() -> dict:
    """Return search settings from admin config, falling back to env defaults."""
    try:
        from src.settings import load_settings
        settings = dict(load_settings())
    except Exception:
        settings = {}
    # Headless/native deployments do not necessarily have an admin settings
    # database.  Require an explicit Odysseus-prefixed override so ordinary UI
    # configuration remains authoritative by default.
    env_provider = os.environ.get("ODYSSEUS_SEARCH_PROVIDER", "").strip().lower()
    if env_provider:
        settings["search_provider"] = env_provider
    return settings


def _get_search_instance() -> str:
    """Return the active search API URL from admin settings, falling back to env var."""
    settings = _get_search_settings()
    url = (settings.get("search_url") or "").strip()
    if url:
        return url.rstrip("/")
    return SEARXNG_INSTANCE


def _get_provider_key(provider: str) -> str:
    """Return the API key for a specific provider, with scoped legacy fallback."""
    settings = _get_search_settings()
    key_map = {
        "brave": "brave_api_key",
        "google_pse": "google_pse_key",
        "tavily": "tavily_api_key",
        "serper": "serper_api_key",
        "you_com": "ydc_api_key",
    }
    field = key_map.get(provider, "")
    if field:
        val = (settings.get(field) or "").strip()
        if val:
            return val
    # Legacy fallback: old shared search_api_key field. Scope strictly to the
    # active keyed search_provider so a legacy key for one vendor is never sent
    # to a different fallback vendor (or to optional-key You.com).
    legacy = (settings.get("search_api_key") or "").strip()
    active_provider = (settings.get("search_provider") or "").strip().lower()
    if legacy and provider in _KEYED_PROVIDERS and provider == active_provider:
        return legacy
    env_map = {
        # DATA_BRAVE_API_KEY is the historical Odysseus name; BRAVE_API_KEY is
        # the standard name used by headless runners and the Brave SDK.
        "brave": ("DATA_BRAVE_API_KEY", "BRAVE_API_KEY"),
        "google_pse": ("GOOGLE_API_KEY",),
        "tavily": ("TAVILY_API_KEY",),
        "serper": ("SERPER_API_KEY",),
        "you_com": ("YDC_API_KEY",),
    }
    for env_name in env_map.get(provider, ()):
        value = (os.environ.get(env_name) or "").strip()
        if value:
            return value
    return ""


def _get_result_count() -> int:
    """Return configured result count, default 5."""
    settings = _get_search_settings()
    try:
        return int(settings.get("search_result_count", 5))
    except (ValueError, TypeError):
        return 5


def provider_configured(provider: str) -> bool:
    """Configuration readiness only; a configured engine can still fail upstream."""
    if provider in {"searxng", "searxng_yep"}:
        # Only the Docker install brings its own search server.
        return local_server.answers(_get_search_instance())
    if provider in _KEYLESS_PROVIDERS:
        return True
    if provider not in _KEYED_PROVIDERS:
        return False
    if not _get_provider_key(provider):
        return False
    if provider == "google_pse":
        return bool(_get_search_settings().get("google_pse_cx") or os.environ.get("GOOGLE_PSE_CX"))
    return True


# Canonical SafeSearch levels: "strict" (default), "moderate", "off".
# Each provider has its own knob name and value space -- see _safesearch_for(...).
_SAFESEARCH_LEVELS = ("strict", "moderate", "off")


def _get_safesearch_level() -> str:
    """Return configured SafeSearch level normalized to a canonical value."""
    settings = _get_search_settings()
    raw = (settings.get("search_safesearch") or "strict").strip().lower()
    if raw in _SAFESEARCH_LEVELS:
        return raw
    aliases = {
        "on": "strict", "high": "strict", "2": "strict",
        "medium": "moderate", "1": "moderate", "default": "moderate",
        "none": "off", "disabled": "off", "0": "off",
    }
    return aliases.get(raw, "strict")


def _safesearch_for(provider: str) -> Optional[str]:
    """Translate the canonical SafeSearch level into provider-specific values."""
    level = _get_safesearch_level()
    if provider == "searxng":
        return {"strict": "2", "moderate": "1", "off": "0"}[level]
    if provider == "brave":
        return level
    if provider == "duckduckgo_lib":
        return {"strict": "on", "moderate": "moderate", "off": "off"}[level]
    if provider == "duckduckgo_html":
        return {"strict": "1", "moderate": "-1", "off": "-2"}[level]
    if provider == "google_pse":
        return None if level == "off" else "active"
    if provider == "serper":
        return None if level == "off" else "active"
    if provider == "you_com":
        # You.com Search API: safesearch=off|moderate|strict
        return level
    return None


# ── Shared news / release intent helpers ──

_NEWS_HINTS = (
    "news", "nyheter", "headlines", "breaking", "idag",
    "current events", "what's happening", "what is happening",
    "noticias", "ultima hora", "titulares", "actualidad", "novedades",
    "que ha pasado", "que esta pasando",
)
_NEWS_EVENT_HINT_RE = re.compile(
    r"\b(?:deport(?:ation|ed|ing)?|arrest(?:ed|s)?|election(?:s)?|"
    r"evacuat(?:e|ed|ion)|flood(?:ing|s|ed)?|sanction(?:s|ed)?|"
    r"elecciones|terremoto|inundacion(?:es)?|sanciones)\b",
    re.IGNORECASE,
)
_SOFTWARE_RELEASE_HINTS = (
    "github",
    "gitlab",
    "release",
    "releases",
    "version",
    "versions",
    "versiones",
    "changelog",
    "change log",
    "pypi",
    "npm",
    "package",
)


def _is_news_query_intent(query: str) -> bool:
    folded = fold_accents(str(query or "")).casefold()
    is_software_release = any(h in folded for h in _SOFTWARE_RELEASE_HINTS)
    if is_software_release:
        return False
    return (
        any(h in folded for h in _NEWS_HINTS)
        or bool(_NEWS_EVENT_HINT_RE.search(folded))
        or (
            bool(re.search(r"\b(?:developments|avances)\b", folded, re.I))
            and bool(re.search(
                r"\b(?:latest|recent|today|this\s+(?:week|month)|past\s+(?:week|month)|"
                r"hoy|esta\s+semana|ultima\s+semana|este\s+mes|recientes?)\b",
                folded,
                re.I,
            ))
        )
    )


# ── SearXNG ──

# Verified against pinned SearXNG 2026.10.24: `google` returns access denied
# and `yep` returns HTTP error; `brave` (exact ISO dates) and `google cse`
# (high availability, ~0.3s) work reliably, with `duckduckgo` working when
# language is `auto`. Deployments can override via SEARXNG_GENERAL_ENGINES.
_GENERAL_ENGINES = os.environ.get("SEARXNG_GENERAL_ENGINES", "brave,google cse,duckduckgo")
_SEARXNG_TOTAL_BUDGET_S = 12.0


def searxng_search_api(
    query: str,
    count: Optional[int] = None,
    categories: str = "general",
    time_filter: Optional[str] = None,
    *,
    engines: Optional[str] = None,
    provider_label: str = "searxng",
) -> List[dict]:
    """Search using SearXNG JSON API. Returns list of normalized result dicts."""
    count = count if count is not None else _get_result_count()
    instance = _get_search_instance()
    headers = {"User-Agent": WEB_FETCH_USER_AGENT}
    detected_lang = detect_query_language(query)
    params = {
        "q": query,
        "format": "json",
        "language": detected_lang,
        "safesearch": _safesearch_for("searxng"),
    }
    is_news = _is_news_query_intent(query)
    if is_news and categories == "general":
        params["categories"] = "news"
        if time_filter in ("day", "week", "month", "year"):
            params["time_range"] = time_filter
    else:
        params["categories"] = categories
        if time_filter in ("day", "week", "month", "year"):
            params["time_range"] = time_filter
        if categories == "general" and _GENERAL_ENGINES:
            params["engines"] = _GENERAL_ENGINES
    if engines:
        params["categories"] = categories or "general"
        params["engines"] = engines

    deadline = time.monotonic() + _SEARXNG_TOTAL_BUDGET_S
    active_params = params
    try:
        def _parse_results(results):
            out = []
            for rank_idx, r in enumerate(results[:count], start=1):
                url = r.get("url", "")
                if not url:
                    continue
                row = {
                    "title": r.get("title", ""),
                    "url": url,
                    "snippet": r.get("content", ""),
                    "provider": "searxng",
                    "provider_rank": rank_idx,
                    "engines": r.get("engines", []),
                    "query": query,
                }
                _attach_normalized_date(
                    row,
                    r.get("publishedDate"),
                    r.get("pubdate"),
                    snippet_fallback=True,
                )
                out.append(row)
            return out

        def _run(search_params):
            remaining = deadline - time.monotonic()
            if remaining <= 0.4:
                return [], {}
            response = httpx.get(
                f"{instance}/search",
                params=search_params,
                headers=headers or None,
                timeout=min(8.0, remaining),
            )
            response.raise_for_status()
            data = response.json()
            return _parse_results(data.get("results", [])), data

        parsed, data = _run(active_params)
        if not parsed and active_params.get("categories") == "news":
            fallback = {**active_params, "categories": "general"}
            if _GENERAL_ENGINES:
                fallback["engines"] = _GENERAL_ENGINES
            logger.info(
                "SearXNG news search returned 0 results for %r; retrying general engines",
                query,
            )
            active_params = fallback
            parsed, data = _run(active_params)
        if not parsed and active_params.get("language") and active_params.get("language") != "auto":
            fallback = dict(active_params)
            fallback["language"] = "auto"
            logger.info(
                "SearXNG language-pinned (%s) search returned 0 results for %r; retrying with auto",
                active_params.get("language"),
                query,
            )
            active_params = fallback
            parsed, data = _run(active_params)
        if not parsed and active_params.get("engines"):
            fallback = dict(active_params)
            fallback.pop("engines", None)
            logger.info(
                "SearXNG pinned engines returned 0 results for %r; retrying default engines",
                query,
            )
            parsed, data = _run(fallback)
        logger.info(f"SearXNG JSON API returned {len(parsed)} results for: {query}")
        if not parsed:
            unresponsive = data.get("unresponsive_engines") if isinstance(data, dict) else None
            if unresponsive:
                logger.info(f"SearXNG unresponsive engines for {query!r}: {unresponsive}")
                refused = refused_engines.get()
                if refused is not None:
                    general = {name.strip() for name in _GENERAL_ENGINES.split(",")}
                    refused.update((str(row[0]), str(row[1])) for row in unresponsive
                                   if isinstance(row, (list, tuple)) and len(row) > 1
                                   and (str(row[0]) in general or str(row[0]).split(" ")[0] in general))
            _record_provider_outcome(provider_label, "empty", count=0)
        else:
            _record_provider_outcome(provider_label, "ok", count=len(parsed))
        return parsed
    except Exception as e:
        logger.warning(f"SearXNG JSON API search failed: {e}")
        http_code = (
            e.response.status_code
            if isinstance(e, httpx.HTTPStatusError) and e.response is not None
            else 0
        )
        # Never hammer the same SearXNG instance's HTML endpoint after a 429 or
        # auth/quota rejection; record the cooldown immediately instead.
        allow_html_fallback = http_code not in (401, 402, 403, 429)
        remaining = deadline - time.monotonic()
        html_results = (
            searxng_search(
                query,
                max_results=count,
                search_params=active_params,
                timeout=min(8.0, remaining),
            )
            if allow_html_fallback and remaining > 0.4
            else []
        )
        if html_results:
            logger.info(f"SearXNG HTML fallback returned {len(html_results)} results for: {query}")
            _record_provider_outcome(provider_label, "ok", count=len(html_results))
        else:
            status = (
                _classify_http_status(e.response.status_code)
                if isinstance(e, httpx.HTTPStatusError) and e.response is not None
                else "network_error"
            )
            retry_after = (
                _parse_retry_after(e.response)
                if isinstance(e, httpx.HTTPStatusError)
                and e.response is not None
                and e.response.status_code == 429
                else None
            )
            err_msg = (
                f"HTTP {e.response.status_code}"
                if isinstance(e, httpx.HTTPStatusError) and e.response is not None
                else type(e).__name__
            )
            _record_provider_outcome(
                provider_label, status, error=err_msg, retry_after_s=retry_after,
            )
        return html_results


def searxng_search(query, max_results=10, *, search_params=None, timeout: float = 8.0):
    """Search using SearXNG instance - parsing HTML."""
    instance = _get_search_instance()
    req_headers = {"User-Agent": WEB_FETCH_USER_AGENT}
    # Transport fallback must not change the user's retrieval constraints.
    # In particular omit only JSON formatting, not publication time/category.
    params = {
        key: value
        for key, value in (search_params or {}).items()
        if key in {"categories", "engines", "language", "time_range"}
    }
    params.update({"q": query, "safesearch": _safesearch_for("searxng")})
    try:
        response = httpx.get(
            f"{instance}/search",
            params=params,
            headers=req_headers,
            timeout=max(0.5, float(timeout)),
        )
        if response.is_success:
            soup = BeautifulSoup(response.text, "html.parser")
            results = []
            for rank_idx, article in enumerate(soup.select("article.result")[:max_results], start=1):
                title_elem = article.select_one("h3 a")
                if not title_elem:
                    continue
                title = title_elem.get_text(strip=True)
                url = title_elem.get("href", "")
                if not url:
                    continue
                snippet_elem = article.select_one("p.content")
                snippet = snippet_elem.get_text(strip=True) if snippet_elem else ""
                time_elem = article.select_one("time[datetime]") or article.select_one("time")
                raw_date = ""
                if time_elem is not None:
                    raw_date = str(time_elem.get("datetime") or time_elem.get_text(strip=True) or "").strip()
                row = {
                    "title": title,
                    "url": url,
                    "snippet": snippet,
                    "provider": "searxng",
                    "provider_rank": rank_idx,
                    "query": query,
                }
                _attach_normalized_date(row, raw_date, snippet_fallback=True)
                results.append(row)
            logger.info(f"SearXNG search (HTML) returned {len(results)} results")
            return results
    except Exception as e:
        logger.error(f"SearXNG search failed: {e}")
    return []


# ── Brave ──

def brave_search(query: str, count: Optional[int] = None, time_filter: Optional[str] = None) -> List[dict]:
    """Search using Brave API with key from admin settings or env var."""
    count = count if count is not None else _get_result_count()
    api_key = _get_provider_key("brave") or os.environ.get("DATA_BRAVE_API_KEY") or ""
    return _brave_search_impl(query, count, time_filter, search_config={"brave_api_key": api_key})


def _brave_search_impl(query: str, count: int, time_filter: Optional[str] = None, search_config: dict = None) -> List[dict]:
    """Core Brave API call. Returns a list of result dicts or an empty list on failure."""
    config = search_config or {}
    brave_api_key = config.get("brave_api_key") or os.environ.get("DATA_BRAVE_API_KEY")
    if not brave_api_key:
        logger.warning("Brave API key not found, returning empty results for fallback")
        _record_provider_outcome("brave", "auth_error", error="missing API key")
        return []

    headers = {"X-Subscription-Token": brave_api_key, "Accept": "application/json"}
    params = {
        "q": query,
        "count": count,
        "safesearch": _safesearch_for("brave"),
        "extra_snippets": "true",
    }
    if time_filter:
        # Official Brave Web Search API freshness codes: pd/pw/pm/py.
        time_map = {"day": "pd", "week": "pw", "month": "pm", "year": "py"}
        if time_filter in time_map:
            params["freshness"] = time_map[time_filter]

    logger.info(f"Executing Brave search with query: {query}")
    try:
        response = httpx.get(
            "https://api.search.brave.com/res/v1/web/search",
            headers=headers,
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
        if response.status_code == 429:
            retry_after = _parse_retry_after(response)
            _record_provider_outcome("brave", "rate_limited", error="HTTP 429", retry_after_s=retry_after)
            raise RateLimitError("Brave rate limit hit")
        response.raise_for_status()
    except RateLimitError as e:
        error_logger.error(str(e))
        return []
    except httpx.HTTPStatusError as e:
        code = e.response.status_code if e.response is not None else 0
        _record_provider_outcome("brave", _classify_http_status(code), error=f"HTTP {code}")
        error_logger.error(f"Brave search HTTP {code}: {e}")
        return []
    except httpx.RequestError as e:
        _record_provider_outcome("brave", "network_error", error=str(e)[:200])
        error_logger.error(f"NetworkError during Brave search: {e}")
        return []

    try:
        data = response.json()
    except json.JSONDecodeError as e:
        _record_provider_outcome("brave", "parse_error", error=str(e)[:200])
        logger.error(f"Failed to parse Brave API response: {e}")
        return []

    results: List[dict] = []
    seen_urls = set()

    def _append_item(item: dict) -> None:
        if not isinstance(item, dict):
            return
        url = str(item.get("url") or "").strip()
        if not url or url in seen_urls:
            return
        seen_urls.add(url)
        snippet = str(item.get("description") or item.get("content") or "").strip()
        extra = item.get("extra_snippets")
        if isinstance(extra, list) and len(snippet) < 320:
            extras = [str(s).strip() for s in extra[:2] if isinstance(s, str) and s.strip()]
            if extras:
                snippet = (snippet + " " + " ".join(extras)).strip() if snippet else " ".join(extras)
        row = {
            "title": str(item.get("title") or ""),
            "url": url,
            "snippet": snippet,
            "provider": "brave",
            "provider_rank": len(results) + 1,
        }
        _attach_normalized_date(
            row,
            item.get("page_age"),
            item.get("age"),
            item.get("date"),
            snippet_fallback=True,
        )
        results.append(row)

    if isinstance(data, dict):
        web_items = (data.get("web") or {}).get("results") or []
        news_items = (data.get("news") or {}).get("results") or []
        if (time_filter or _is_news_query_intent(query)) and news_items:
            # Interleave top fresh news items while keeping web results within count.
            for item in news_items[: max(1, count // 2)]:
                if len(results) >= count:
                    break
                _append_item(item)
        for item in web_items:
            if len(results) >= count:
                break
            _append_item(item)

    _record_provider_outcome("brave", "ok" if results else "empty", count=len(results))
    logger.info(f"Brave search returned {len(results)} results")
    return results


# ── DuckDuckGo (free, no key) ──

def _is_duckduckgo_host(host: str) -> bool:
    """True only for duckduckgo.com and its subdomains."""
    host = (host or "").lower()
    return host == "duckduckgo.com" or host.endswith(".duckduckgo.com")


def _resolve_ddg_redirect(raw: str) -> str:
    """Resolve a DuckDuckGo /l/?uddg= redirect URL to its destination."""
    if not raw:
        return raw
    resolved = raw
    if resolved.startswith("//"):
        resolved = "https:" + resolved
    elif resolved.startswith("/"):
        resolved = urljoin("https://html.duckduckgo.com", resolved)
    try:
        parsed = urlparse(resolved)
        if _is_duckduckgo_host(parsed.hostname) and parsed.path.rstrip("/") == "/l":
            qs = parse_qs(parsed.query)
            if "uddg" in qs:
                return qs["uddg"][0]
    except Exception:
        pass
    return resolved


_DDG_CAPTCHA_MARKERS = (
    "anomaly-modal",
    "bots use duckduckgo",
    "cc=botnet",
    "unfortunately, bots",
    "please complete the following challenge",
)


def duckduckgo_search(query: str, count: Optional[int] = None, time_filter: Optional[str] = None) -> List[dict]:
    """Search using DuckDuckGo via the optional ddgs library or HTML fallback."""
    count = count if count is not None else _get_result_count()
    time_map = {"day": "d", "week": "w", "month": "m", "year": "y"}
    timelimit = time_map.get(time_filter) if time_filter else None

    def _html_fallback() -> List[dict]:
        params = {"q": query, "kp": _safesearch_for("duckduckgo_html")}
        if timelimit:
            params["df"] = timelimit
        try:
            response = httpx.get(
                "https://html.duckduckgo.com/html/",
                params=params,
                headers={"User-Agent": WEB_FETCH_USER_AGENT},
                timeout=min(REQUEST_TIMEOUT, 5),
            )
            status_code = getattr(response, "status_code", 200)
            body_low = (getattr(response, "text", "") or "").lower()
            if status_code == 202 or any(m in body_low for m in _DDG_CAPTCHA_MARKERS):
                _record_provider_outcome("duckduckgo", "captcha", error=f"HTTP {status_code} CAPTCHA")
                logger.warning("DuckDuckGo HTML search returned CAPTCHA/bot challenge (HTTP %s)", status_code)
                return []
            if status_code == 429:
                _record_provider_outcome(
                    "duckduckgo", "rate_limited", error="HTTP 429", retry_after_s=_parse_retry_after(response),
                )
                return []
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")
            parsed = []
            for rank_idx, result in enumerate(soup.select(".result")[:count], start=1):
                link = result.select_one(".result__a")
                if not link:
                    continue
                url = _resolve_ddg_redirect(link.get("href", ""))
                if not url:
                    continue
                snippet_el = result.select_one(".result__snippet")
                row = {
                    "title": link.get_text(" ", strip=True),
                    "url": url,
                    "snippet": snippet_el.get_text(" ", strip=True) if snippet_el else "",
                    "provider": "duckduckgo",
                    "provider_rank": rank_idx,
                }
                _attach_normalized_date(row, snippet_fallback=True)
                parsed.append(row)
            _record_provider_outcome("duckduckgo", "ok" if parsed else "empty", count=len(parsed))
            logger.info(f"DuckDuckGo HTML search returned {len(parsed)} results")
            return parsed
        except httpx.HTTPStatusError as e:
            code = e.response.status_code if e.response is not None else 0
            _record_provider_outcome("duckduckgo", _classify_http_status(code), error=f"HTTP {code}")
            logger.warning(f"DuckDuckGo HTML search HTTP {code}: {e}")
            return []
        except Exception as e:
            _record_provider_outcome("duckduckgo", "network_error", error=str(e)[:200])
            logger.warning(f"DuckDuckGo HTML search failed: {e}")
            return []

    try:
        from ddgs import DDGS
    except ImportError:
        logger.warning("duckduckgo-search package not installed; using HTML fallback")
        return _html_fallback()

    try:
        ddgs = DDGS()
        raw = ddgs.text(
            query,
            max_results=count,
            timelimit=timelimit,
            safesearch=_safesearch_for("duckduckgo_lib"),
        )
        results = []
        for rank_idx, item in enumerate(raw or (), start=1):
            url = item.get("href", "")
            if not url:
                continue
            row = {
                "title": item.get("title", ""),
                "url": url,
                "snippet": item.get("body", ""),
                "provider": "duckduckgo",
                "provider_rank": rank_idx,
            }
            _attach_normalized_date(row, item.get("date"), snippet_fallback=True)
            results.append(row)
        logger.info(f"DuckDuckGo search returned {len(results)} results")
        if results:
            _record_provider_outcome("duckduckgo", "ok", count=len(results))
            return results
        return _html_fallback()
    except Exception as e:
        logger.warning(f"DuckDuckGo search failed: {e}")
        return _html_fallback()


# ── Google Programmable Search Engine ──

def google_pse_search(query: str, count: Optional[int] = None, time_filter: Optional[str] = None) -> List[dict]:
    """Search using Google PSE (Custom Search JSON API)."""
    count = count if count is not None else _get_result_count()
    settings = _get_search_settings()
    api_key = _get_provider_key("google_pse") or os.environ.get("GOOGLE_API_KEY", "")
    cx = (settings.get("google_pse_cx") or "").strip() or os.environ.get("GOOGLE_PSE_CX", "")

    if not api_key or not cx:
        logger.warning("Google PSE: missing API key or CX ID")
        _record_provider_outcome("google_pse", "auth_error", error="missing API key or CX")
        return []

    params = {
        "key": api_key,
        "cx": cx,
        "q": query,
        "num": min(count, 10),  # Google PSE max is 10 per request
    }
    safe = _safesearch_for("google_pse")
    if safe:
        params["safe"] = safe
    if time_filter:
        time_map = {"day": "d1", "week": "w1", "month": "m1", "year": "y1"}
        if time_filter in time_map:
            params["dateRestrict"] = time_map[time_filter]

    try:
        response = httpx.get(
            "https://www.googleapis.com/customsearch/v1",
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
        if response.status_code == 429:
            _record_provider_outcome(
                "google_pse", "rate_limited", error="HTTP 429", retry_after_s=_parse_retry_after(response),
            )
            raise RateLimitError("Google PSE rate limit hit")
        response.raise_for_status()
    except RateLimitError as e:
        error_logger.error(str(e))
        return []
    except httpx.HTTPStatusError as e:
        code = e.response.status_code if e.response is not None else 0
        # Never log raw `e`: httpx includes the full request URL containing ?key=<secret>.
        _record_provider_outcome("google_pse", _classify_http_status(code), error=f"HTTP {code}")
        error_logger.error("Google PSE search failed (HTTP %s)", code)
        return []
    except httpx.RequestError as e:
        err_kind = type(e).__name__
        _record_provider_outcome("google_pse", "network_error", error=err_kind)
        error_logger.error("Google PSE search failed (%s)", err_kind)
        return []

    try:
        data = response.json()
    except json.JSONDecodeError as e:
        _record_provider_outcome("google_pse", "parse_error", error=str(e)[:200])
        error_logger.error(f"Google PSE returned invalid JSON: {e}")
        return []

    results = []
    for rank_idx, item in enumerate(data.get("items", [])[:count], start=1):
        url = item.get("link", "")
        if not url:
            continue
        pagemap = item.get("pagemap") if isinstance(item.get("pagemap"), dict) else {}
        metatags = pagemap.get("metatags") if isinstance(pagemap.get("metatags"), list) else []
        meta0 = metatags[0] if metatags and isinstance(metatags[0], dict) else {}
        row = {
            "title": item.get("title", ""),
            "url": url,
            "snippet": item.get("snippet", ""),
            "provider": "google_pse",
            "provider_rank": rank_idx,
        }
        mod_norm = ""
        for mod_cand in (meta0.get("article:modified_time"), meta0.get("og:updated_time")):
            if isinstance(mod_cand, str) and mod_cand.strip():
                mod_norm = normalize_published_date(mod_cand.strip())
                if mod_norm:
                    break
        _attach_normalized_date(
            row,
            meta0.get("article:published_time"),
            meta0.get("og:published_time"),
            meta0.get("pubdate"),
            meta0.get("date"),
            # When the page exposes only modified/updated metadata, do not let
            # Google's snippet prefix (which commonly echoes og:updated_time)
            # masquerade as a publication date.
            snippet_fallback=not bool(mod_norm),
        )
        if not row.get("published_date") and mod_norm:
            row["modified_date"] = mod_norm
            row["date_kind"] = "modified"
        results.append(row)

    _record_provider_outcome("google_pse", "ok" if results else "empty", count=len(results))
    logger.info(f"Google PSE returned {len(results)} results")
    return results


# ── Tavily ──

def tavily_search(query: str, count: Optional[int] = None, time_filter: Optional[str] = None) -> List[dict]:
    """Search using Tavily API. Requires tavily_api_key or TAVILY_API_KEY env var."""
    count = count if count is not None else _get_result_count()
    api_key = _get_provider_key("tavily") or os.environ.get("TAVILY_API_KEY", "")
    if not api_key:
        logger.warning("Tavily: no API key configured")
        _record_provider_outcome("tavily", "auth_error", error="missing API key")
        return []

    is_news = _is_news_query_intent(query)
    payload: dict = {
        "query": query,
        "max_results": count,
        "include_answer": False,
    }
    if _get_safesearch_level() != "off":
        payload["safe_search"] = True
    if is_news:
        payload["topic"] = "news"
    if time_filter in ("day", "week", "month", "year"):
        if is_news:
            payload["days"] = {"day": 1, "week": 7, "month": 30, "year": 365}[time_filter]
        else:
            # Tavily `days` only applies to topic="news"; general search uses `time_range`.
            payload["time_range"] = time_filter

    try:
        response = httpx.post(
            "https://api.tavily.com/search",
            json=payload,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=REQUEST_TIMEOUT,
        )
        if response.status_code == 429:
            _record_provider_outcome(
                "tavily", "rate_limited", error="HTTP 429", retry_after_s=_parse_retry_after(response),
            )
            raise RateLimitError("Tavily rate limit hit")
        response.raise_for_status()
    except RateLimitError as e:
        error_logger.error(str(e))
        return []
    except httpx.HTTPStatusError as e:
        code = e.response.status_code if e.response is not None else 0
        _record_provider_outcome("tavily", _classify_http_status(code), error=f"HTTP {code}")
        error_logger.error(f"Tavily search HTTP {code}: {e}")
        return []
    except httpx.RequestError as e:
        _record_provider_outcome("tavily", "network_error", error=str(e)[:200])
        error_logger.error(f"Tavily search failed: {e}")
        return []

    try:
        data = response.json()
    except json.JSONDecodeError as e:
        _record_provider_outcome("tavily", "parse_error", error=str(e)[:200])
        error_logger.error(f"Tavily returned invalid JSON: {e}")
        return []

    results = []
    for rank_idx, item in enumerate(data.get("results", [])[:count], start=1):
        url = item.get("url", "")
        if not url:
            continue
        row = {
            "title": item.get("title", ""),
            "url": url,
            "snippet": item.get("content", ""),
            "provider": "tavily",
            "provider_rank": rank_idx,
        }
        _attach_normalized_date(row, item.get("published_date"), snippet_fallback=True)
        results.append(row)

    _record_provider_outcome("tavily", "ok" if results else "empty", count=len(results))
    logger.info(f"Tavily returned {len(results)} results")
    return results


# ── Serper.dev ──

def serper_search(query: str, count: Optional[int] = None, time_filter: Optional[str] = None) -> List[dict]:
    """Search using Serper.dev API. Requires serper_api_key or SERPER_API_KEY env var."""
    count = count if count is not None else _get_result_count()
    api_key = _get_provider_key("serper") or os.environ.get("SERPER_API_KEY", "")
    if not api_key:
        logger.warning("Serper: no API key configured")
        _record_provider_outcome("serper", "auth_error", error="missing API key")
        return []

    payload = {
        "q": query,
        "num": count,
    }
    safe = _safesearch_for("serper")
    if safe:
        payload["safe"] = safe
    if time_filter:
        time_map = {"day": "qdr:d", "week": "qdr:w", "month": "qdr:m", "year": "qdr:y"}
        if time_filter in time_map:
            payload["tbs"] = time_map[time_filter]

    try:
        response = httpx.post(
            "https://google.serper.dev/search",
            json=payload,
            headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
            timeout=REQUEST_TIMEOUT,
        )
        if response.status_code == 429:
            _record_provider_outcome(
                "serper", "rate_limited", error="HTTP 429", retry_after_s=_parse_retry_after(response),
            )
            raise RateLimitError("Serper rate limit hit")
        response.raise_for_status()
    except RateLimitError as e:
        error_logger.error(str(e))
        return []
    except httpx.HTTPStatusError as e:
        code = e.response.status_code if e.response is not None else 0
        _record_provider_outcome("serper", _classify_http_status(code), error=f"HTTP {code}")
        error_logger.error(f"Serper search HTTP {code}: {e}")
        return []
    except httpx.RequestError as e:
        _record_provider_outcome("serper", "network_error", error=str(e)[:200])
        error_logger.error(f"Serper search failed: {e}")
        return []

    try:
        data = response.json()
    except json.JSONDecodeError as e:
        _record_provider_outcome("serper", "parse_error", error=str(e)[:200])
        error_logger.error(f"Serper returned invalid JSON: {e}")
        return []

    results = []
    for rank_idx, item in enumerate(data.get("organic", [])[:count], start=1):
        url = item.get("link", "")
        if not url:
            continue
        row = {
            "title": item.get("title", ""),
            "url": url,
            "snippet": item.get("snippet", ""),
            "provider": "serper",
            "provider_rank": rank_idx,
        }
        _attach_normalized_date(row, item.get("date"), snippet_fallback=True)
        results.append(row)

    _record_provider_outcome("serper", "ok" if results else "empty", count=len(results))
    logger.info(f"Serper returned {len(results)} results")
    return results


# ── You.com ──
#
# Keyless by default: the free agent search endpoint needs no account
# (100 searches/day). With YDC_API_KEY (or the ydc_api_key setting) it uses
# the keyed Web Search API instead. Both return the same {results: {web,
# news}} shape. Spec: https://you.com/specs/openapi_search_v1.yaml

_YOU_COM_UA = "youdotcom-integration/odysseus-dev-odysseus"
_YOU_COM_FREE_URL = "https://api.you.com/v1/agents/search"
_YOU_COM_KEYED_URL = "https://ydc-index.io/v1/search"


def _you_com_headers(api_key: str = "") -> dict:
    """Headers for You.com hosts only: attribution UA, optional X-API-Key."""
    headers = {
        "User-Agent": _YOU_COM_UA,
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    if api_key:
        headers["X-API-Key"] = api_key
    return headers


def _you_com_parse_results(data: dict, count: int) -> List[dict]:
    """Normalize You.com {results: {web, news}} into Odysseus result dicts."""
    results_block = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results_block, dict):
        return []
    raw_web = results_block.get("web")
    items = raw_web if isinstance(raw_web, list) else []
    if not items:
        raw_news = results_block.get("news")
        items = raw_news if isinstance(raw_news, list) else []
    parsed = []
    for item in items[:count]:
        if not isinstance(item, dict):
            continue
        url = item.get("url", "")
        if not isinstance(url, str) or not url.strip():
            continue
        snippets = item.get("snippets") or []
        if isinstance(snippets, list):
            snippet = " ".join(
                s.strip() for s in snippets[:2] if isinstance(s, str) and s.strip()
            )
        else:
            snippet = ""
        if not snippet:
            snippet = item.get("description", "") or ""
        parsed.append({
            "title": str(item.get("title") or ""),
            "url": url,
            "snippet": str(snippet or ""),
            "age": str(item.get("page_age") or ""),
        })
    return parsed


def you_com_search(query: str, count: Optional[int] = None, time_filter: Optional[str] = None) -> List[dict]:
    """Search using You.com. Works without a key; YDC_API_KEY is optional."""
    if not query or not query.strip():
        return []
    api_key = _get_provider_key("you_com")
    max_count = 100 if api_key else 50
    try:
        count = int(count) if count is not None else _get_result_count()
    except (ValueError, TypeError):
        count = _get_result_count()
    count = max(1, min(count, max_count))
    payload = {
        "query": query,
        "count": count,
    }
    safe = _safesearch_for("you_com")
    if safe:
        payload["safesearch"] = safe
    if time_filter:
        time_map = {"day": "day", "week": "week", "month": "month", "year": "year"}
        if time_filter in time_map:
            payload["freshness"] = time_map[time_filter]

    url = _YOU_COM_KEYED_URL if api_key else _YOU_COM_FREE_URL
    headers = _you_com_headers(api_key)
    mode = "keyed" if api_key else "keyless"
    logger.info("Executing You.com %s search with query: %s", mode, query)
    try:
        response = httpx.post(
            url,
            json=payload,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
        if response.status_code == 429:
            _record_provider_outcome(
                "you_com", "rate_limited", error="HTTP 429", retry_after_s=_parse_retry_after(response),
            )
            raise RateLimitError(
                "You.com rate limit hit" if api_key
                else "You.com free tier limit hit; set YDC_API_KEY for higher limits"
            )
        response.raise_for_status()
    except RateLimitError as e:
        error_logger.error(str(e))
        return []
    except httpx.HTTPStatusError as e:
        status = e.response.status_code if e.response is not None else 0
        _record_provider_outcome("you_com", _classify_http_status(status), error=f"HTTP {status}")
        if api_key and status in (401, 403):
            hint = "check YDC_API_KEY"
        elif status == 402:
            hint = "out of credits" if api_key else "free tier limit hit; set YDC_API_KEY for higher limits"
        else:
            hint = "upstream error"
        error_logger.error(f"You.com search failed ({status or '?'}, {hint})")
        return []
    except httpx.RequestError as e:
        _record_provider_outcome("you_com", "network_error", error=str(e)[:200])
        error_logger.error(f"You.com search failed: {e}")
        return []

    try:
        data = response.json()
    except json.JSONDecodeError as e:
        _record_provider_outcome("you_com", "parse_error", error=str(e)[:200])
        error_logger.error(f"You.com returned invalid JSON: {e}")
        return []

    results = _you_com_parse_results(data, count)
    _record_provider_outcome("you_com", "ok" if results else "empty", count=len(results))
    logger.info(f"You.com returned {len(results)} results")
    return results


# ── Exa MCP (free, keyless, opt-in) ──
#
# Fixed public MCP JSON-RPC endpoint (no API key required; rate-limited free tier).
# Note: web_search_exa does not expose a SafeSearch toggle; it sends only the
# public search query (never session history or PII).

_EXA_MCP_URL = "https://mcp.exa.ai/mcp"
# Require the full Exa MCP record header (preceded by start-of-text or a blank
# line, with Title, URL, optional metadata, and Highlights/Text) so scraped page
# excerpts quoting bare "Title: ..." lines cannot split or inject fake results.
_EXA_BLOCK_SPLIT_RE = re.compile(
    r"(?:\A|\r?\n\r?\n+)(?=Title:\s+\S[^\n]*\r?\n"
    r"(?:(?:Author|Published(?: Date)?|ID|Score):\s*[^\n]*\r?\n)*"
    r"URL:\s*https?://\S+\r?\n"
    r"(?:(?:Author|Published(?: Date)?|ID|Score):\s*[^\n]*\r?\n)*"
    r"(?:Highlights|Text):)"
)
_EXA_EMPTY_MSG_RE = re.compile(r"^\s*no\s+(?:search\s+)?results?\b", re.I)


def _classify_exa_error_text(msg: str) -> str:
    low = str(msg or "").lower()
    if any(tok in low for tok in ("429", "rate limit", "too many requests", "quota", "limit exceeded")):
        return "rate_limited"
    return "http_error"


def _extract_exa_mcp_text_with_status(raw_body: str) -> tuple[str, Optional[str], str]:
    """Extract concatenated text from an Exa MCP SSE or JSON response plus error status."""
    body = str(raw_body or "").strip()
    if not body:
        return "", None, ""
    payloads: List[dict] = []
    if body.startswith("{"):
        try:
            obj = json.loads(body)
            if isinstance(obj, dict):
                payloads.append(obj)
        except json.JSONDecodeError:
            return "", "parse_error", "invalid JSON envelope"
    else:
        for line in body.splitlines():
            stripped = line.strip()
            if not stripped.startswith("data:"):
                continue
            chunk = stripped[5:].strip()
            if not chunk or chunk == "[DONE]":
                continue
            try:
                obj = json.loads(chunk)
                if isinstance(obj, dict):
                    payloads.append(obj)
            except json.JSONDecodeError:
                continue
        if not payloads:
            return "", "parse_error", "unparseable SSE body"

    texts: List[str] = []
    error_messages: List[str] = []
    saw_valid_result = False
    for payload in payloads:
        err = payload.get("error")
        if err:
            err_msg = err.get("message") if isinstance(err, dict) else str(err)
            err_text = str(err_msg or "JSON-RPC error")[:160]
            return "", _classify_exa_error_text(err_text), err_text
        result = payload.get("result")
        if not isinstance(result, dict):
            continue
        content = result.get("content")
        if result.get("isError"):
            items = content if isinstance(content, list) else ()
            parts = [
                item["text"].strip()
                for item in items
                if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str)
            ]
            error_messages.append(" ".join(parts).strip() or "MCP tool error")
            continue
        if not isinstance(content, list):
            return "", "parse_error", "malformed MCP result.content"
        saw_valid_result = True
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                texts.append(item["text"])
    if not texts and error_messages:
        combined_err = "; ".join(error_messages)[:160]
        return "", _classify_exa_error_text(combined_err), combined_err
    if not saw_valid_result:
        return "", "parse_error", "missing MCP result envelope"
    return "\n\n".join(texts), None, ""


def _extract_exa_mcp_text(raw_body: str) -> str:
    """Extract concatenated text content from an Exa MCP SSE or JSON response."""
    text, _err_status, _err_detail = _extract_exa_mcp_text_with_status(raw_body)
    return text


def _parse_exa_mcp_text(text: str, count: int) -> List[dict]:
    """Parse extracted Exa MCP markdown text into normalized result dicts."""
    if not text or not text.strip():
        return []
    blocks = _EXA_BLOCK_SPLIT_RE.split(text.strip())
    results: List[dict] = []
    for block in blocks:
        block = block.strip()
        if not block.startswith("Title:"):
            continue
        title = ""
        url = ""
        published = ""
        author = ""
        body_lines: List[str] = []
        in_body = False
        for line in block.splitlines():
            if not in_body:
                if line.startswith("Title:"):
                    title = line[6:].strip()
                elif line.startswith("URL:"):
                    url = line[4:].strip()
                elif line.startswith("Published Date:"):
                    published = line[15:].strip()
                elif line.startswith("Published:"):
                    published = line[10:].strip()
                elif line.startswith("Author:"):
                    author = line[7:].strip()
                elif line.startswith(("Highlights:", "Text:")):
                    rest = line.split(":", 1)[1].strip()
                    if rest:
                        body_lines.append(rest)
                    in_body = True
                elif line.strip() == "":
                    if url:
                        in_body = True
            else:
                body_lines.append(line)
        if not url or not url.startswith(("http://", "https://")):
            continue
        highlights = "\n".join(body_lines).strip()
        if len(highlights) > 4000:
            highlights = highlights[:4000].rstrip()
        snippet_flat = re.sub(r"\s+", " ", highlights).strip()
        row = {
            "title": title or url,
            "url": url,
            "snippet": snippet_flat[:800],
            "provider": "exa_mcp",
            "provider_rank": len(results) + 1,
        }
        if len(highlights) >= 200:
            row["highlights"] = highlights
        if author and author.upper() != "N/A":
            row["author"] = author
        _attach_normalized_date(row, published if published.upper() != "N/A" else "")
        results.append(row)
        if len(results) >= count:
            break
    return results


def _parse_exa_mcp_results(raw_body: str, count: int) -> List[dict]:
    """Parse Exa MCP ``web_search_exa`` markdown output into normalized dicts."""
    text = _extract_exa_mcp_text(raw_body)
    return _parse_exa_mcp_text(text, count)


def exa_mcp_search(query: str, count: Optional[int] = None, time_filter: Optional[str] = None) -> List[dict]:
    """Search using Exa's keyless public MCP endpoint (opt-in free provider)."""
    if not query or not query.strip():
        return []
    try:
        count = int(count) if count is not None else _get_result_count()
    except (ValueError, TypeError):
        count = _get_result_count()
    count = max(1, min(count, 20))

    arguments: dict = {
        "query": query.strip(),
        "numResults": count,
    }
    if time_filter in ("day", "week", "month", "year"):
        arguments["objective"] = (
            f"Prioritize authoritative primary sources published within the past {time_filter}."
        )
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "web_search_exa",
            "arguments": arguments,
        },
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "User-Agent": WEB_FETCH_USER_AGENT,
    }
    logger.info("Executing Exa MCP keyless search with query: %s", query)
    try:
        response = httpx.post(
            _EXA_MCP_URL,
            json=payload,
            headers=headers,
            timeout=min(REQUEST_TIMEOUT, 12),
        )
        if response.status_code == 429:
            _record_provider_outcome(
                "exa_mcp", "rate_limited", error="HTTP 429", retry_after_s=_parse_retry_after(response),
            )
            error_logger.error("Exa MCP rate limit hit")
            return []
        response.raise_for_status()
    except httpx.HTTPStatusError as e:
        code = e.response.status_code if e.response is not None else 0
        _record_provider_outcome("exa_mcp", _classify_http_status(code), error=f"HTTP {code}")
        error_logger.error("Exa MCP search failed (HTTP %s)", code)
        return []
    except httpx.RequestError as e:
        _record_provider_outcome("exa_mcp", "network_error", error=str(e)[:200])
        error_logger.error("Exa MCP search failed: %s", e)
        return []

    extracted_text, err_status, err_detail = _extract_exa_mcp_text_with_status(response.text)
    if err_status:
        _record_provider_outcome("exa_mcp", err_status, error=err_detail)
        logger.warning("Exa MCP returned error envelope (%s): %s", err_status, err_detail)
        return []
    results = _parse_exa_mcp_text(extracted_text, count)
    if not results and extracted_text.strip() and not _EXA_EMPTY_MSG_RE.match(extracted_text.strip()):
        # Non-empty body with zero parsed items indicates upstream format drift.
        _record_provider_outcome("exa_mcp", "parse_error", error="unexpected Exa MCP output format")
    else:
        _record_provider_outcome("exa_mcp", "ok" if results else "empty", count=len(results))
    logger.info("Exa MCP returned %d results", len(results))
    return results


# ── Bing News RSS (free, keyless, opt-in news vertical) ──

_BING_NEWS_RSS_URL = "https://www.bing.com/news/search"
_MAX_RSS_BYTES = 2_000_000


def _resolve_bing_news_url(raw_url: str) -> str:
    """Unwrap Bing News ``apiclick.aspx?...&url=<target>`` redirects safely."""
    url = str(raw_url or "").strip()
    if not url:
        return ""
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if (host == "bing.com" or host.endswith(".bing.com")) and "apiclick" in parsed.path.lower():
            qs = parse_qs(parsed.query)
            target = (qs.get("url") or [""])[0].strip()
            if target.startswith(("http://", "https://")):
                return target
    except ValueError:
        pass
    return url if url.startswith(("http://", "https://")) else ""


_BING_XML_FORBIDDEN_RE = re.compile(r"<!\s*(?:doctype|entity)\b", re.I)


def _is_bing_host(url: str) -> bool:
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower().rstrip(".")
        return parsed.scheme == "https" and (host == "bing.com" or host.endswith(".bing.com"))
    except ValueError:
        return False


def _parse_rss_xml_safe(raw_xml: str) -> ET.Element:
    """Parse RSS XML while forbidding DOCTYPE and internal entity expansion.

    Validates first with stdlib ``xml.parsers.expat`` (whose handlers fire on
    CPython even though C ``_elementtree.XMLParser`` does not expose ``.parser``),
    paired with a full-document declaration regex.
    """
    import xml.parsers.expat as _expat

    if _BING_XML_FORBIDDEN_RE.search(raw_xml):
        raise ET.ParseError("XML DOCTYPE/ENTITY declarations are forbidden")

    def _reject(*_args, **_kwargs):
        raise ET.ParseError("XML DOCTYPE/ENTITY declarations are forbidden")

    checker = _expat.ParserCreate()
    checker.StartDoctypeDeclHandler = _reject
    checker.EntityDeclHandler = _reject
    checker.UnparsedEntityDeclHandler = _reject
    checker.ExternalEntityRefHandler = lambda *_a: 0
    try:
        checker.Parse(raw_xml.encode("utf-8"), True)
    except _expat.ExpatError as exc:
        raise ET.ParseError(str(exc)) from exc
    return ET.fromstring(raw_xml)


def bing_news_rss_search(query: str, count: Optional[int] = None, time_filter: Optional[str] = None) -> List[dict]:
    """Search recent news via Bing News RSS feed (no API key required)."""
    if not query or not query.strip():
        return []
    try:
        count = int(count) if count is not None else _get_result_count()
    except (ValueError, TypeError):
        count = _get_result_count()
    count = max(1, min(count, 25))

    lang = detect_query_language(query)
    adlt_map = {"strict": "strict", "moderate": "moderate", "off": "off"}
    params = {
        "q": query.strip(),
        "format": "rss",
        "mkt": "es-ES" if lang == "es" else "en-US",
        "adlt": adlt_map.get(_get_safesearch_level(), "strict"),
    }
    if time_filter in ("day", "week", "month"):
        interval = {"day": "7", "week": "8", "month": "9"}[time_filter]
        params["qft"] = f'interval="{interval}"'

    logger.info("Executing Bing News RSS search with query: %s", query)
    raw_bytes = bytearray()
    target_url = _BING_NEWS_RSS_URL
    req_params: Optional[dict] = params
    try:
        for _hop in range(3):
            with httpx.stream(
                "GET",
                target_url,
                params=req_params,
                headers={"User-Agent": WEB_FETCH_USER_AGENT},
                timeout=min(REQUEST_TIMEOUT, 10),
                follow_redirects=False,
            ) as response:
                if response.status_code in (301, 302, 303, 307, 308):
                    loc = str(response.headers.get("location") or "").strip()
                    next_url = urljoin(target_url, loc) if loc else ""
                    if not next_url or not _is_bing_host(next_url):
                        _record_provider_outcome("bing_news_rss", "http_error", error="blocked off-host redirect")
                        return []
                    target_url = next_url
                    req_params = None
                    continue
                if response.status_code == 429:
                    _record_provider_outcome(
                        "bing_news_rss", "rate_limited", error="HTTP 429", retry_after_s=_parse_retry_after(response),
                    )
                    error_logger.error("Bing News RSS rate limit hit")
                    return []
                response.raise_for_status()
                for chunk in response.iter_bytes():
                    raw_bytes.extend(chunk)
                    if len(raw_bytes) > _MAX_RSS_BYTES:
                        _record_provider_outcome("bing_news_rss", "parse_error", error="oversized RSS response")
                        return []
                encoding = response.encoding or "utf-8"
                break
        else:
            _record_provider_outcome("bing_news_rss", "http_error", error="too many redirects")
            return []
    except httpx.HTTPStatusError as e:
        code = e.response.status_code if e.response is not None else 0
        _record_provider_outcome("bing_news_rss", _classify_http_status(code), error=f"HTTP {code}")
        error_logger.error("Bing News RSS HTTP %s", code)
        return []
    except httpx.RequestError as e:
        _record_provider_outcome("bing_news_rss", "network_error", error=type(e).__name__)
        error_logger.error("Bing News RSS failed: %s", e)
        return []

    raw_xml = bytes(raw_bytes).decode(encoding, errors="replace")
    try:
        root = _parse_rss_xml_safe(raw_xml)
    except ET.ParseError as e:
        _record_provider_outcome("bing_news_rss", "parse_error", error=str(e)[:200])
        logger.warning("Bing News RSS returned invalid XML: %s", e)
        return []

    results: List[dict] = []
    for item in root.findall(".//item"):
        title = " ".join((item.findtext("title") or "").split())
        url = _resolve_bing_news_url(item.findtext("link") or "")
        if not url:
            continue
        desc_raw = item.findtext("description") or ""
        snippet = " ".join(BeautifulSoup(desc_raw, "html.parser").get_text(" ", strip=True).split()) if "<" in desc_raw else " ".join(desc_raw.split())
        pub_date = (item.findtext("pubDate") or "").strip()
        row = {
            "title": title or url,
            "url": url,
            "snippet": snippet[:600],
            "provider": "bing_news_rss",
            "provider_rank": len(results) + 1,
        }
        _attach_normalized_date(row, pub_date)
        if time_filter and is_within_time_window(row.get("published_date"), time_filter) is False:
            continue
        results.append(row)
        if len(results) >= count:
            break

    _record_provider_outcome("bing_news_rss", "ok" if results else "empty", count=len(results))
    logger.info("Bing News RSS returned %d results", len(results))
    return results


# ── Hacker News Algolia API (free, keyless, opt-in tech/release vertical) ──

_HN_ALGOLIA_URL = "https://hn.algolia.com/api/v1/search"


def hn_algolia_search(query: str, count: Optional[int] = None, time_filter: Optional[str] = None) -> List[dict]:
    """Search Hacker News stories via Algolia's public API (no API key required)."""
    if not query or not query.strip():
        return []
    try:
        count = int(count) if count is not None else _get_result_count()
    except (ValueError, TypeError):
        count = _get_result_count()
    count = max(1, min(count, 20))

    params: dict = {
        "query": query.strip(),
        "tags": "story",
        "hitsPerPage": count,
    }
    if time_filter in ("day", "week", "month", "year"):
        window_s = {"day": 28 * 3600, "week": 7 * 86400, "month": 31 * 86400, "year": 366 * 86400}[time_filter]
        params["numericFilters"] = f"created_at_i>{int(time.time()) - window_s}"

    logger.info("Executing HN Algolia search with query: %s", query)
    try:
        response = httpx.get(
            _HN_ALGOLIA_URL,
            params=params,
            headers={"Accept": "application/json", "User-Agent": WEB_FETCH_USER_AGENT},
            timeout=min(REQUEST_TIMEOUT, 10),
        )
        if response.status_code == 429:
            _record_provider_outcome(
                "hn_algolia", "rate_limited", error="HTTP 429", retry_after_s=_parse_retry_after(response),
            )
            return []
        response.raise_for_status()
    except httpx.HTTPStatusError as e:
        code = e.response.status_code if e.response is not None else 0
        _record_provider_outcome("hn_algolia", _classify_http_status(code), error=f"HTTP {code}")
        error_logger.error("HN Algolia HTTP %s", code)
        return []
    except httpx.RequestError as e:
        _record_provider_outcome("hn_algolia", "network_error", error=str(e)[:200])
        error_logger.error("HN Algolia failed: %s", e)
        return []

    try:
        data = response.json()
    except json.JSONDecodeError as e:
        _record_provider_outcome("hn_algolia", "parse_error", error=str(e)[:200])
        return []

    hits = data.get("hits") or []
    if not hits:
        from src.search_intent import SEARCH_STOPWORDS, SHORT_QUERY_SUBJECTS, unicode_tokens
        _hn_extra_filler = {"new", "newest", "released", "release", "releases", "github", "docs"}
        focused = [
            t for t in unicode_tokens(query, fold=True)
            if (len(t) > 2 or t in SHORT_QUERY_SUBJECTS)
            and t not in SEARCH_STOPWORDS
            and t not in _hn_extra_filler
            and not t.isdigit()
        ][:4]
        focused_q = " ".join(focused)
        if len(focused) >= 2 and focused_q.casefold() != query.strip().casefold():
            try:
                retry_resp = httpx.get(
                    _HN_ALGOLIA_URL,
                    params={**params, "query": focused_q},
                    headers={"Accept": "application/json", "User-Agent": WEB_FETCH_USER_AGENT},
                    timeout=min(REQUEST_TIMEOUT, 8),
                )
                if getattr(retry_resp, "status_code", 200) == 200:
                    hits = (retry_resp.json() or {}).get("hits") or []
            except Exception:
                pass

    results: List[dict] = []
    for hit in hits[:count]:
        if not isinstance(hit, dict):
            continue
        obj_id = str(hit.get("objectID") or "").strip()
        hn_url = f"https://news.ycombinator.com/item?id={obj_id}" if obj_id else ""
        url = str(hit.get("url") or hn_url).strip()
        if not url or not url.startswith(("http://", "https://")):
            continue
        title = str(hit.get("title") or "").strip()
        points = hit.get("points") or 0
        comments = hit.get("num_comments") or 0
        story_text = str(hit.get("story_text") or "").strip()
        if story_text and "<" in story_text:
            story_text = " ".join(BeautifulSoup(story_text, "html.parser").get_text(" ", strip=True).split())
        meta_note = f"HN discussion: {points} points, {comments} comments"
        if hn_url and url != hn_url:
            meta_note += f" ({hn_url})"
        snippet = f"{story_text[:360]} — {meta_note}".strip(" —") if story_text else meta_note
        row = {
            "title": title or url,
            "url": url,
            "snippet": snippet,
            "provider": "hn_algolia",
            "provider_rank": len(results) + 1,
        }
        # created_at is the Hacker News submission timestamp, not the external
        # publisher's publication date; mark external links as "discussed".
        _attach_normalized_date(
            row,
            str(hit.get("created_at") or ""),
            date_kind="published" if url == hn_url else "discussed",
        )
        results.append(row)

    _record_provider_outcome("hn_algolia", "ok" if results else "empty", count=len(results))
    logger.info("HN Algolia returned %d results", len(results))
    return results
