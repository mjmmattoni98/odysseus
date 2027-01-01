"""Local-model request shaping: thinking budget, prefix pin, cache metrics, idle tracking."""
from __future__ import annotations

import threading
import time
from typing import Any, Optional

_IDLE_LOCK = threading.Lock()
_LAST_USED: dict[str, float] = {}


def mark_local_endpoint_used(url: str) -> None:
    key = _idle_key(url)
    if not key:
        return
    with _IDLE_LOCK:
        _LAST_USED[key] = time.time()


def idle_seconds(url: str) -> Optional[float]:
    key = _idle_key(url)
    if not key:
        return None
    with _IDLE_LOCK:
        last = _LAST_USED.get(key)
    if last is None:
        return None
    return max(0.0, time.time() - last)


def idle_snapshot() -> dict[str, float]:
    now = time.time()
    with _IDLE_LOCK:
        return {key: max(0.0, now - stamp) for key, stamp in _LAST_USED.items()}


def _idle_key(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        from urllib.parse import urlparse
        parsed = urlparse(raw if "://" in raw else "http://" + raw)
        host = (parsed.hostname or "").lower()
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if host:
            return f"{host}:{port}"
    except Exception:
        pass
    return raw.rstrip("/").lower()


def thinking_budget_tokens(settings: dict[str, Any] | None = None) -> int:
    raw = 0
    if settings is None:
        try:
            from src.settings import load_settings
            settings = load_settings()
        except Exception:
            settings = {}
    try:
        raw = int((settings or {}).get("local_thinking_budget_tokens") or 0)
    except (TypeError, ValueError):
        raw = 0
    return max(0, min(raw, 65536))


def idle_unload_seconds(settings: dict[str, Any] | None = None) -> int:
    if settings is None:
        try:
            from src.settings import load_settings
            settings = load_settings()
        except Exception:
            settings = {}
    try:
        raw = int((settings or {}).get("local_idle_unload_seconds") or 0)
    except (TypeError, ValueError):
        raw = 0
    return max(0, min(raw, 86400))


def apply_thinking_budget(payload: dict, url: str, *, max_tokens: int | None = None, thinking_on: bool = True) -> None:
    """Attach a hard thinking budget and keep answer room on local servers."""
    from src.model_context import is_local_endpoint

    if not url or not is_local_endpoint(url):
        return
    if not thinking_on:
        return
    budget = thinking_budget_tokens()
    cap = int(max_tokens or payload.get("max_tokens") or payload.get("max_completion_tokens") or 0)
    if budget <= 0 and cap >= 1024:
        # answer_room: leave a quarter of the reply cap for the visible answer.
        budget = max(512, int(cap * 0.75))
    if budget <= 0:
        return
    if cap > 0:
        budget = min(budget, max(1, cap - max(256, cap // 4)))
    # llama.cpp and Strata accept these names; skip Ollama, which uses think/effort.
    try:
        from src.ollama_capabilities import is_ollama_url
        if is_ollama_url(url, probe=False):
            return
    except Exception:
        pass
    payload.setdefault("thinking_budget_tokens", budget)
    payload.setdefault("reasoning_budget_tokens", budget)


def apply_prefix_pin(payload: dict, url: str, messages: list | None) -> None:
    """Pin a long shared document prefix for local follow-up questions."""
    from src.model_context import is_local_endpoint

    if not url or not is_local_endpoint(url) or not messages:
        return
    first_user = ""
    user_turns = 0
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        user_turns += 1
        if not first_user:
            content = message.get("content")
            first_user = content if isinstance(content, str) else ""
    if user_turns < 2 or len(first_user) < 2048:
        return
    payload.setdefault("cache_prompt", True)
    try:
        from src.strata_runtime import fingerprint_strata_url
        if fingerprint_strata_url(url):
            payload.setdefault("strata_prefix", {"messages": 1})
    except Exception:
        pass


def extract_cache_read_tokens(usage: dict | None, timings: dict | None = None) -> int:
    usage = usage or {}
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        for key in ("cached_tokens", "cache_read_tokens", "cached"):
            value = details.get(key)
            if isinstance(value, (int, float)) and value > 0:
                return int(value)
    for key in ("cache_read_tokens", "cached_tokens", "prompt_cache_hit_tokens"):
        value = usage.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return int(value)
    if isinstance(timings, dict):
        value = timings.get("cache_n")
        if isinstance(value, (int, float)) and value > 0:
            return int(value)
    return 0
