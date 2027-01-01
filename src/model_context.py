"""
model_context.py

Query and cache model context window sizes from OpenAI-compatible APIs.
Provides token estimation for context usage tracking.
"""

import ipaddress
import logging
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1", "host.docker.internal"}
_PRIVATE_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)

# Tailscale uses the CGNAT range 100.64.0.0/10, NOT all of 100.0.0.0/8.
# A bare "100." prefix would classify public addresses (e.g. AWS ranges
# under 100.x outside the CGNAT block) as local; routes/model_routes.py
# already narrows this the same way for endpoint classification.
_TAILSCALE_CGNAT = ipaddress.ip_network("100.64.0.0/10")


def _in_tailscale_range(host: str) -> bool:
    try:
        return ipaddress.ip_address(host) in _TAILSCALE_CGNAT
    except ValueError:
        return False


def _is_private_ip_literal(host: str) -> bool:
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return any(ip in network for network in _PRIVATE_NETWORKS)


def _normalize_base_for_compare(url: str) -> str:
    url = (url or "").strip().rstrip("/")
    for suffix in ("/chat/completions", "/models", "/completions", "/v1/messages"):
        if url.endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
    return url


# Enabled endpoint rows as (normalized base, kind, has_key). Every provider
# detection and local check consults them, so a short TTL keeps request paths
# from hitting the database on each call. Keyed by the session factory so a
# swapped database (tests, reconfiguration) is never served stale rows.
_ENDPOINT_ROWS_TTL_SECONDS = 5.0
_endpoint_rows_cache: Optional[Tuple[float, object, list]] = None


def invalidate_endpoint_kind_cache() -> None:
    """Forget cached endpoint rows (call after endpoint create/update/delete)."""
    global _endpoint_rows_cache
    _endpoint_rows_cache = None


def _endpoint_kind_rows() -> list:
    global _endpoint_rows_cache
    from core.database import SessionLocal, ModelEndpoint
    now = time.monotonic()
    cached = _endpoint_rows_cache
    if cached is not None and cached[1] is SessionLocal and now - cached[0] < _ENDPOINT_ROWS_TTL_SECONDS:
        return cached[2]
    db = SessionLocal()
    try:
        rows = [
            (
                _normalize_base_for_compare(getattr(ep, "base_url", "") or ""),
                (getattr(ep, "endpoint_kind", None) or "auto").strip().lower(),
                bool(getattr(ep, "api_key", None)),
            )
            for ep in db.query(ModelEndpoint).filter(ModelEndpoint.is_enabled == True).all()
        ]
    finally:
        db.close()
    _endpoint_rows_cache = (now, SessionLocal, rows)
    return rows


def _configured_endpoint_kind(url: str) -> Optional[str]:
    """Return configured endpoint kind for a chat/base URL when available."""
    target = _normalize_base_for_compare(url)
    if not target:
        return None
    if "core.database" not in sys.modules:
        return None
    try:
        for base, kind, has_key in _endpoint_kind_rows():
            if not base:
                continue
            if target != base and not target.startswith(base + "/"):
                continue
            if kind in ("local", "api", "proxy", "ollama"):
                return kind
            if has_key:
                parsed = urlparse(base)
                host = (parsed.hostname or "").lower()
                path = (parsed.path or "").rstrip("/")
                if parsed.port != 11434 and "ollama" not in host and (path.endswith("/v1") or "/openai" in path):
                    return "proxy"
            return "auto"
    except Exception:
        return None


def is_local_endpoint(url: str) -> bool:
    """Check if URL points to a local/private/tailscale address."""
    kind = _configured_endpoint_kind(url)
    if kind in ("api", "proxy"):
        return False
    if kind == "local":
        return True
    if kind == "ollama":
        # Registered Ollama servers (e.g. Cookbook serves) are self-hosted;
        # only Ollama Cloud keeps its cloud classification.
        try:
            host = (urlparse(url).hostname or "").lower()
        except Exception:
            host = ""
        return not (host == "ollama.com" or host.endswith(".ollama.com"))
    try:
        host = urlparse(url).hostname or ""
        return host in _LOCAL_HOSTS or _is_private_ip_literal(host) or _in_tailscale_range(host)
    except Exception:
        return False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_CONTEXT = 128000
REQUEST_TIMEOUT = 5

# Known context windows for major API models (used as fallback when /models
# endpoint doesn't report context_length).
# Substring matching — use the shortest unique prefix so variants get caught.
KNOWN_CONTEXT_WINDOWS = {
    # --- Anthropic ---
    'claude-fable-5-2': 1000000,
    'claude-fable-5': 1000000,
    'claude-mythos-5-2': 1000000,
    'claude-mythos-5': 1000000,
    'claude-opus-5-6': 1000000,
    'claude-opus-5-5': 1000000,
    'claude-opus-5': 1000000,
    'claude-opus-4-8': 1000000,
    'claude-opus-4-7': 1000000,
    'claude-opus-4-6': 1000000,
    'claude-opus-4-5': 200000,
    'claude-opus-4': 200000,
    'claude-sonnet-5': 1000000,
    'claude-sonnet-4-6': 1000000,
    'claude-sonnet-4': 200000,
    'claude-haiku-5-5': 1000000,
    'claude-haiku-4': 200000,
    'claude-haiku-3-5': 200000,
    'claude-3-5-sonnet': 200000,
    'claude-3-5-haiku': 200000,
    'claude-3-opus': 200000,
    'claude-3-sonnet': 200000,
    'claude-3-haiku': 200000,

    # --- OpenAI ---
    'gpt-6-astra': 1050000,
    'gpt-6.2-astra': 1050000,
    'gpt-6.3-astra': 1050000,
    'gpt-6-sol': 1050000,
    'gpt-6.1-sol': 1050000,
    'gpt-6.2-sol': 1050000,
    'gpt-6.1-terra': 1050000,
    'gpt-6-luna': 1050000,
    'gpt-5.6-sol': 1050000,
    'gpt-5.6-terra': 1050000,
    'gpt-5.6-luna': 1050000,
    'gpt-5.5': 1050000,
    'gpt-5.4': 1050000,
    'gpt-5.4-mini': 400000,
    'gpt-5.4-nano': 400000,
    'gpt-5.2': 400000,
    'gpt-5': 400000,
    'gpt-5-mini': 400000,
    'gpt-5-nano': 400000,
    'gpt-4.1': 1047576,
    'gpt-4.1-mini': 1047576,
    'gpt-4.1-nano': 1047576,
    'gpt-4o': 128000,
    'gpt-4o-mini': 128000,
    'gpt-4-turbo': 128000,
    'gpt-4': 8192,
    'gpt-3.5-turbo': 16385,
    'o1': 200000,
    'o1-mini': 128000,
    'o1-pro': 200000,
    'o3': 200000,
    'o3-mini': 200000,
    'o4-mini': 200000,

    # --- DeepSeek ---
    'deepseek-chat': 64000,
    'deepseek-coder': 64000,
    'deepseek-reasoner': 64000,
    'deepseek-r1': 64000,
    'deepseek-v3': 64000,
    'deepseek-v2': 64000,
    'deepseek-v4': 64000,
    # Provider aliases used by configured Odysseus endpoints may omit the
    # generation name. Keep them out of the unknown/small-model fallback,
    # which otherwise trims multi-turn tool history to ~1K tokens.
    'deepseek-flash': 64000,

    # --- Google ---
    'gemini-2.5-pro': 1048576,
    'gemini-2.5-flash': 1048576,
    'gemini-2.0-flash': 1048576,
    'gemini-1.5-pro': 1048576,
    'gemini-1.5-flash': 1048576,
    'gemma-4': 262144,
    'gemma-3': 128000,
    'gemma-2': 8192,

    # --- Local / open-weight families (Ollama & friends). context_length from
    # the published model cards; the live serving window is discovered from
    # Ollama /api/ps when the model is loaded (see _ollama_ps_context).
    'granite-4': 131072,
    'lfm2.5': 128000,
    'lfm2': 32768,
    'ornith-1.5': 262144,
    'laguna-xs': 262144,

    # --- Mistral ---
    'mistral-large': 128000,
    'mistral-medium': 32000,
    'mistral-small': 32000,
    'mistral-nemo': 128000,
    'mistral-7b': 32000,
    'mixtral': 32000,
    'codestral': 32000,
    'pixtral': 128000,

    # --- xAI ---
    'grok-4': 131072,
    'grok-3': 131072,
    'grok-2': 131072,

    # --- Meta / Llama ---
    'llama-4': 1048576,
    'llama-3.3': 131072,
    'llama-3.2': 131072,
    'llama-3.1': 131072,
    'llama-3': 131072,

    # --- Qwen ---
    'qwen3': 131072,
    'qwen2.5': 131072,
    'qwen2': 32768,
    'qwq': 32768,

    # --- Cohere ---
    'command-r-plus': 128000,
    'command-r': 128000,
    'command-a': 256000,

    # --- Perplexity ---
    'sonar-pro': 200000,
    'sonar': 128000,

    # --- MiniMax ---
    'minimax': 1000000,

    # --- Moonshot / Kimi ---
    'moonshot': 128000,
    'kimi': 128000,

    # --- Microsoft ---
    'phi-4': 16000,
    'phi-3': 128000,

    # --- Nvidia ---
    'nemotron': 131072,

    # --- Yi ---
    'yi-large': 32768,
    'yi-1.5': 16384,

    # --- 01.ai ---
    'yi-lightning': 16384,

    # --- Nous ---
    'hermes': 131072,
    'nous-hermes': 131072,

    # --- Xiaomi ---
    'mimo-v2.5-pro': 1048576,
    'mimo-v2.5': 1048576,

    # --- Open community ---
    'dolphin': 32768,
    'mythomax': 4096,
    'wizard': 32768,
    'openchat': 8192,
    'solar': 32768,
}

# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
_context_cache: Dict[Tuple[str, str], Tuple[int, bool]] = {}
# Local endpoints can restart with a different --max-model-len / num_ctx while
# keeping the same model id, so their answers only live briefly. Without this
# every request paid a database lookup plus synchronous probes (/slots,
# /api/ps, /v1/models).
_LOCAL_CONTEXT_TTL_SECONDS = 20.0
_local_context_cache: Dict[Tuple[str, str], Tuple[float, int, bool]] = {}
# Last serving window /api/ps reported per (Ollama root, model). Ollama's /v1
# surface cannot carry num_ctx, so this is the best evidence of what the
# server allocates when the model is not loaded right now.
_serving_context_seen: Dict[Tuple[str, str], int] = {}
_clock = time.monotonic
# A local server can restart with another window under the same model name, and a
# server that did not answer may answer later. Those results are kept only long
# enough to serve the lookups of one chat turn.
_RECENT_CONTEXT_SECONDS = 5.0
_recent_context_cache: Dict[Tuple[str, str], Tuple[float, Tuple[int, bool]]] = {}


def _get_context_length_cached(endpoint_url: str, model: str) -> Tuple[int, bool]:
    """Return (context_length, known). ``known`` is False only when the value is a
    bare DEFAULT_CONTEXT fallback (no endpoint report and not in the known table)."""
    configured_kind = _configured_endpoint_kind(endpoint_url)
    is_local = is_local_endpoint(endpoint_url)
    # Key on (endpoint_url, model): the same model id can be served by two
    # different remote endpoints with different real context windows (e.g. a
    # capped proxy vs. the full provider), so caching by model id alone would
    # serve one endpoint's window for the other (issue #2603).
    cache_key = (endpoint_url, model)
    if not is_local and cache_key in _context_cache:
        return _context_cache[cache_key]
    if is_local:
        cached = _local_context_cache.get(cache_key)
        if cached is not None and _clock() - cached[0] < _LOCAL_CONTEXT_TTL_SECONDS:
            return cached[1], cached[2]
    recent = _recent_context_cache.get(cache_key)
    if recent and time.monotonic() - recent[0] < _RECENT_CONTEXT_SECONDS:
        return recent[1]

    ctx, known = _query_context_length(endpoint_url, model)
    # Only cache non-default values to allow retry on next request.
    if is_local and (known or ctx != DEFAULT_CONTEXT):
        _local_context_cache[cache_key] = (_clock(), ctx, known)
    elif not is_local and (ctx != DEFAULT_CONTEXT or configured_kind in ("api", "proxy")):
        _context_cache[cache_key] = (ctx, known)
    else:
        if len(_recent_context_cache) > 256:
            _recent_context_cache.clear()
        _recent_context_cache[cache_key] = (time.monotonic(), (ctx, known))
    logger.info(f"Context length for {model}: {ctx}")
    return ctx, known


def _configured_context_window(endpoint_url: str, model: str) -> Optional[int]:
    """Admin-set Ollama ``num_ctx`` for this model, if any (Settings → Added Models).

    Checked outside the discovery cache so a saved value applies on the next call.
    Imported lazily: this module sits below ``src.model_customization``.
    """
    from src.model_customization import context_window_override
    return context_window_override(endpoint_url, model)


def get_context_length(endpoint_url: str, model: str) -> int:
    """Get the context window size for a model.

    Queries /v1/models on the endpoint and looks for context_length
    or context_window fields. Caches result per (endpoint, model).
    Falls back to DEFAULT_CONTEXT if unavailable.

    This waits for the network. Async code has to call it through
    ``asyncio.to_thread``, or a model server that does not answer stops every
    other request.
    """
    return get_context_length_known(endpoint_url, model)[0]


def get_context_length_known(endpoint_url: str, model: str) -> Tuple[int, bool]:
    """Like ``get_context_length`` but also returns whether the window was actually
    discovered (endpoint-reported or in the known-models table) rather than the bare
    DEFAULT_CONTEXT fallback. Callers that *scale* a budget off the window must not
    trust an unknown value — a fallback 128K isn't proof the model holds 128K
    (review on #4122)."""
    from src.ollama_capabilities import ollama_api_root
    compat_path = "/v1" in urlparse(endpoint_url).path
    ollama_local = is_local_endpoint(endpoint_url) and bool(
        ollama_api_root(endpoint_url, probe=not compat_path)
    )
    if not ollama_local:
        override = _configured_context_window(endpoint_url, model)
        if override:
            return override, True
        return _get_context_length_cached(endpoint_url, model)
    ctx, known = _get_context_length_cached(endpoint_url, model)
    from src.assistant_preferences import context_limit, explicit_context_limit
    if compat_path:
        # /v1 cannot carry num_ctx; every explicit cap is a ceiling over the
        # context the server actually allocated, never a reason to over-budget it.
        limit = explicit_context_limit(endpoint_url, model)
        if not limit:
            return ctx, known
        return (min(ctx, limit) if known else limit), True
    limit = context_limit(endpoint_url, model)
    return (min(ctx, limit) if known else limit), True


def budget_context_for_model(endpoint_url: str, model: str, *, fallback: int = 0) -> int:
    """Context window to scale the agent input budget against.

    Returns the *freshly discovered* window when it was actually proven
    (endpoint-reported / known table), else 0 so auto-scaling stays conservative.
    Crucially this binds the ``known`` flag to the value it proves — callers must
    not pair this flag with a context length from a *different* lookup (a stale
    local re-query, or a caller that didn't pass one), which would budget off an
    unproven number (review on #4122). On probe error, returns ``fallback`` (the
    caller's best-known value) to preserve prior behaviour."""
    try:
        ctx, known = get_context_length_known(endpoint_url, model)
        return ctx if known else 0
    except Exception:
        return fallback


def _compact_model_name(value: str) -> str:
    """Lowercase and drop punctuation so ''gemma4'' matches ''gemma-4''."""
    return re.sub(r"[^a-z0-9]", "", (value or "").lower())


def _lookup_known(model: str) -> Optional[int]:
    """Check known context windows by substring match.

    Picks the LONGEST matching key so a short key never shadows a more specific
    one. Without this, 'o1' (200k) precedes 'o1-mini' (128k) in the table and a
    first-match return would report o1-mini's window as 200k.

    Matching first tries the raw key, then a punctuation-insensitive form, so
    Ollama-style ids ('gemma4:26b') resolve against hyphenated table keys
    ('gemma-4') instead of falling through to the default window.
    """
    name = (model or "").lower()
    basename = name.split("/")[-1] if "/" in name else name
    basename = basename.split(":")[0]  # strip :free, :extended etc.
    compact_basename = _compact_model_name(basename)
    best_key: Optional[str] = None
    best_ctx: Optional[int] = None
    for key, ctx in KNOWN_CONTEXT_WINDOWS.items():
        if key in basename or key in name:
            pass
        elif compact_basename and _compact_model_name(key) in compact_basename:
            pass
        else:
            continue
        if best_key is None or len(key) > len(best_key):
            best_key, best_ctx = key, ctx
    return best_ctx


def _model_ctx_from_entry(m: dict) -> Optional[int]:
    """Extract a positive context window from one /models catalog entry.

    Checks the common top-level fields first, then a nested meta/model_extra
    object. Returns None when no positive window is reported.
    """
    if not isinstance(m, dict):
        return None
    for field in (
        "context_length",
        "context_window",
        "max_model_len",
        "max_context_length",
        "max_seq_len",
    ):
        val = m.get(field)
        if val and isinstance(val, (int, float)) and val > 0:
            return int(val)
    meta = m.get("meta") or m.get("model_extra") or {}
    if isinstance(meta, dict):
        # n_ctx is the actual serving context (set via -c flag in llama.cpp)
        for field in ("n_ctx", "context_length", "context_window", "max_model_len"):
            val = meta.get(field)
            if val and isinstance(val, (int, float)) and val > 0:
                return int(val)
    return None


# Per-endpoint cache of the {model_id: context_length} map parsed from a
# proxy/api catalog. api/proxy endpoints skip the /models download on every
# lookup because a large catalog is expensive; caching the whole map lets us
# pay that download at most once per endpoint instead of once per model.
_catalog_ctx_cache: Dict[str, Dict[str, int]] = {}


def _proxy_catalog_context(endpoint_url: str, model: str) -> Optional[int]:
    """Context window for a model read from the endpoint's /models catalog.

    Fetches the catalog once per endpoint and caches the full id->context map,
    so an api/proxy endpoint serving a model that isn't in KNOWN_CONTEXT_WINDOWS
    (e.g. a new OpenRouter model) still reports its real window instead of the
    bare default. Returns None when the catalog can't be read or doesn't list a
    positive window for the model.
    """
    cat = _catalog_ctx_cache.get(endpoint_url)
    if cat is None:
        from src.endpoint_resolver import build_models_url
        try:
            r = httpx.get(build_models_url(endpoint_url), timeout=REQUEST_TIMEOUT)
        except Exception as e:
            logger.debug(f"Failed to fetch proxy catalog for context length: {e}")
            return None
        if not r.is_success:
            return None
        cat = {}
        try:
            for m in (r.json().get("data") or []):
                mid = m.get("id") if isinstance(m, dict) else None
                ctx = _model_ctx_from_entry(m) if mid else None
                if mid and ctx:
                    cat[mid] = ctx
        except Exception as e:
            logger.debug(f"Failed to parse proxy catalog for context length: {e}")
            return None
        _catalog_ctx_cache[endpoint_url] = cat

    if model in cat:
        return cat[model]
    # Catalog ids may carry a provider prefix (e.g. "openai/gpt-4o") while the
    # session stores the bare id; match on the trailing segment as a fallback.
    base = model.split("/")[-1]
    for mid, ctx in cat.items():
        if mid.split("/")[-1] == base:
            return ctx
    return None


def _ollama_ps_context(endpoint_url: str, model: str) -> Optional[int]:
    """Context window Ollama actually allocated for a loaded model.

    Ollama's OpenAI-compatible ``/v1`` surface has no way to pass ``num_ctx``,
    so the serving window is the server's own choice (VRAM-tier default or
    ``OLLAMA_CONTEXT_LENGTH``). Reading it back from the native ``/api/ps``
    query keeps agent budgeting honest instead of assuming the model's
    advertised maximum. Every sighting is remembered per (root, model) for
    when the model is unloaded later. Returns ``None`` when the model isn't
    loaded or the endpoint isn't a local Ollama.
    """
    from src.ollama_capabilities import ollama_api_root

    root = ollama_api_root(endpoint_url)
    if not root or not root.startswith(("http://", "https://")):
        return None
    host = (urlparse(root).hostname or "").lower()
    if host == "ollama.com" or host.endswith(".ollama.com"):
        return None
    target = (model or "").strip().lower()
    if not target:
        return None
    try:
        r = httpx.get(f"{root}/api/ps", timeout=REQUEST_TIMEOUT)
        if not r.is_success:
            return None
        for item in (r.json() or {}).get("models") or []:
            if not isinstance(item, dict):
                continue
            names = {
                str(item.get("name") or "").lower(),
                str(item.get("model") or "").lower(),
            }
            ctx = item.get("context_length")
            if not (isinstance(ctx, int) and ctx > 0):
                continue
            for name in names - {""}:
                _serving_context_seen[(root, name)] = ctx
            if target in names:
                return ctx
    except Exception:
        return None
    return None


def _ollama_compat_unloaded_context(endpoint_url: str, model: str, known: Optional[int]) -> int:
    """Budget window for an Ollama ``/v1`` model that is not loaded right now.

    The server — not Odysseus — picks the window when it loads the model
    (``OLLAMA_CONTEXT_LENGTH`` or its VRAM-tier default), and that is often
    far below the model maximum from ``/api/show`` or the name table. Trusting
    the maximum (e.g. 131072 for qwen3 while the server allocates 65536)
    silently truncated long agent runs. Prefer the last allocation ``/api/ps``
    reported for this model; otherwise assume no more than the configured
    default local cap, which errs toward compacting early over overflowing.
    """
    from src.ollama_capabilities import ollama_api_root, model_context_window
    from src.assistant_preferences import default_context_limit

    root = ollama_api_root(endpoint_url)
    seen = _serving_context_seen.get((root, (model or "").strip().lower()))
    if seen:
        return seen
    maximum = model_context_window(endpoint_url, model) or known
    cap = default_context_limit()
    return min(maximum, cap) if maximum else cap


def _slots_base(endpoint_url: str) -> str:
    """llama.cpp serves ``/slots`` at the server root, beside ``/v1``."""
    parsed = urlparse(endpoint_url or "")
    if not parsed.scheme or not parsed.netloc:
        return ""
    path = parsed.path or ""
    prefix = path.split("/v1", 1)[0] if "/v1" in path else ""
    return f"{parsed.scheme}://{parsed.netloc}{prefix.rstrip('/')}"


def _query_context_length(endpoint_url: str, model: str) -> Tuple[int, bool]:
    """Query the model API for context length. Returns (context_length, known) where
    ``known`` is False only for the bare DEFAULT_CONTEXT fallback."""
    known = _lookup_known(model)
    api_ctx = None
    configured_kind = _configured_endpoint_kind(endpoint_url)

    # Large OpenAI-compatible proxies can make /models expensive. If the
    # endpoint is explicitly configured as API/proxy, prefer known context
    # metadata (or the default) over downloading the full catalog.
    if configured_kind in ("api", "proxy"):
        if known:
            logger.info(f"Using known context window for {model}: {known}")
            return known, True
        # Not in the known table: read the real window from the catalog (cached
        # once per endpoint) instead of capping every unknown model at the
        # default — that under-reported large windows on aggregators like
        # OpenRouter (issue #4886).
        api_ctx = _proxy_catalog_context(endpoint_url, model)
        if api_ctx:
            logger.info(f"Proxy catalog reports context window for {model}: {api_ctx}")
            return api_ctx, True
        return DEFAULT_CONTEXT, False

    if is_local_endpoint(endpoint_url):
        from src.ollama_capabilities import ollama_api_root, model_context_window
        # /v1 URLs are only treated as Ollama when that is already known
        # (port 11434, kind "ollama", cached fingerprint): budgeting a
        # llama.cpp/vLLM server must not cost an extra /api/version request.
        compat_path = "/v1" in urlparse(endpoint_url).path
        is_ollama = bool(ollama_api_root(endpoint_url, probe=not compat_path))

        # Try llama.cpp /slots endpoint first — reports actual serving context.
        # Ollama has no /slots, so don't spend a request on it there.
        slots_base = "" if is_ollama else _slots_base(endpoint_url)
        if slots_base:
            try:
                r = httpx.get(f"{slots_base}/slots", timeout=REQUEST_TIMEOUT)
                if r.is_success:
                    slots = r.json()
                    if isinstance(slots, list) and slots:
                        n_ctx = slots[0].get("n_ctx")
                        if n_ctx and isinstance(n_ctx, int) and n_ctx > 0:
                            logger.info(f"llama.cpp /slots reports n_ctx={n_ctx} for {model}")
                            return n_ctx, True
            except (httpx.TimeoutException, httpx.ConnectError) as e:
                # The other addresses are on the same server.
                logger.info(f"No answer from {slots_base} about the context window of {model}: {type(e).__name__}")
                return (known, True) if known else (DEFAULT_CONTEXT, False)
            except Exception:
                pass

            # llama-server only exposes /slots when started with --slots. Its
            # /props endpoint still reports the active serving context, and is the
            # authoritative value for single-slot servers.
            try:
                r = httpx.get(f"{slots_base}/props", timeout=REQUEST_TIMEOUT)
                if r.is_success:
                    props = r.json()
                    generation = props.get("default_generation_settings") if isinstance(props, dict) else None
                    n_ctx = generation.get("n_ctx") if isinstance(generation, dict) else None
                    if n_ctx and isinstance(n_ctx, (int, float)) and n_ctx > 0:
                        logger.info(f"llama.cpp /props reports n_ctx={int(n_ctx)} for {model}")
                        return int(n_ctx), True
            except Exception:
                pass

        # Ollama reports the window it actually allocated for a loaded model.
        # Prefer it over the model's advertised maximum so budgeting matches
        # what /v1 requests will really get (Ollama /v1 cannot carry num_ctx).
        if is_ollama:
            if not compat_path:
                ollama_ctx = model_context_window(endpoint_url, model)
                if ollama_ctx:
                    logger.info("Ollama maximum context_length=%s for %s", ollama_ctx, model)
                    return ollama_ctx, True
            else:
                ollama_ctx = _ollama_ps_context(endpoint_url, model)
                if ollama_ctx:
                    logger.info("Ollama loaded context_length=%s for %s", ollama_ctx, model)
                    return ollama_ctx, True
                ollama_ctx = _ollama_compat_unloaded_context(endpoint_url, model, known)
                logger.info("Ollama /v1 %s is not loaded; budgeting %s tokens", model, ollama_ctx)
                return ollama_ctx, True

    # GitHub Copilot's /models requires auth + X-GitHub-Api-Version headers that
    # aren't available here; an unauthenticated probe just 400s. All Copilot
    # picker models are major API models covered by the known-context table, so
    # rely on that instead of a doomed network call.
    from src.copilot import is_copilot_base
    if is_copilot_base(endpoint_url):
        if known:
            logger.info(f"Using known context window for {model}: {known}")
            return known, True
        return DEFAULT_CONTEXT, False

    from src.endpoint_resolver import build_models_url, get_from_model_server

    models_url = build_models_url(endpoint_url)
    try:
        r = get_from_model_server(models_url, timeout=REQUEST_TIMEOUT)
        if r.is_success:
            data = r.json()
            models_list = data.get("data") or []

            for m in models_list:
                mid = m.get("id", "")
                if mid == model or mid.split("/")[-1] == model.split("/")[-1]:
                    api_ctx = _model_ctx_from_entry(m)
                    break
    except Exception as e:
        logger.debug(f"Failed to query context length for {model}: {e}")

    # For local/self-hosted endpoints, trust the API value (user set --max-model-len)
    # For cloud APIs, use the larger value (API can report low defaults)
    if api_ctx and known:
        _is_local = is_local_endpoint(endpoint_url)
        if _is_local and api_ctx < known:
            logger.info(f"Local endpoint reports {api_ctx} for {model} (known max: {known}) — using API value")
            return api_ctx, True
        result = max(api_ctx, known)
        if api_ctx < known:
            logger.info(f"API reported {api_ctx} for {model}, using known {known} instead")
        return result, True
    if api_ctx:
        return api_ctx, True
    if known:
        logger.info(f"Using known context window for {model}: {known}")
        return known, True

    return DEFAULT_CONTEXT, False


def estimate_text_tokens(value: object) -> int:
    """Estimate tokens for one text value without undercounting Unicode."""

    text = value if isinstance(value, str) else str(value or "")
    dense = 0
    for char in text:
        if ord(char) > 127:
            dense += 1
    return dense + int((len(text) - dense) * 0.3)


# Private alias retained for callers/tests that imported the helper while it was
# internal. New code should use the public name so every context-shaping path
# shares the same Unicode-aware estimate.
_estimate_text_tokens = estimate_text_tokens


def estimate_tokens(messages: List[Dict]) -> int:
    """Rough token estimate for a list of messages.

    Uses chars * 0.3 for Latin-heavy text and approximately one token per CJK
    character. A single global character ratio severely undercounts CJK input
    and can prevent context compaction from running before provider rejection.
    Also adds ~4 tokens per message for role/formatting overhead, and counts
    assistant tool_calls (name + arguments) — a tool-only turn carries
    content=None with the real payload in tool_calls, so ignoring them made the
    estimate (and the compaction/trim gates that rely on it) blind to large
    tool arguments.
    """
    total = 0
    for msg in messages:
        total += 4  # per-message overhead (role, separators)
        # Some adapters require reasoning on prior assistant tool calls.
        # Budget what the request actually retains, without exposing it.
        reasoning = msg.get("reasoning_content")
        if isinstance(reasoning, str):
            total += estimate_text_tokens(reasoning)
        content = msg.get("content", "")
        if isinstance(content, str):
            total += estimate_text_tokens(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    total += estimate_text_tokens(item.get("text", ""))
        # Tool calls carry real payload too: a tool-only assistant turn is stored
        # with content=None and the actual args (e.g. a create_document body) in
        # tool_calls[].function.arguments. Ignoring them made large tool arguments
        # read as ~0 tokens, so the compaction/trim gates missed genuine overflow.
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                name = fn.get("name", "") or ""
                args = fn.get("arguments", "") or ""
                if not isinstance(args, str):
                    args = str(args)  # some shapes store arguments as a dict
                total += 4  # per tool-call overhead (id, type, wrapper)
                total += estimate_text_tokens(str(name) + args)
    return total
