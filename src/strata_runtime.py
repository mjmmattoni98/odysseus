"""Strata local-runtime helpers.

Strata speaks an OpenAI-compatible API and also exposes llama.cpp-shaped
``/props`` and ``/slots``. Discovery must therefore identify it before the
llama.cpp fingerprint, using ``/health`` and ``/v1/status``.
"""
from __future__ import annotations

import json
import logging
import re
import shlex
from typing import Any, Optional
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

_STRATA_URL_CACHE: dict[str, bool] = {}

_STRATA_HEALTH_KEYS = frozenset({"loaded", "engine", "strata", "model_loaded"})
_FAMILY_HINTS = (
    ("qwen3.8-flash-next", "qwen", "iq3_xxs"),
    ("qwen3.8", "qwen", "iq3_xxs"),
    ("qwen3.6", "qwen36", "ud-q4_k_xl"),
    ("inkling", "inkling", "sq-20"),
    ("nemochonk", "nemochonk", "compact"),
    ("hy4", "hy4", "sq-64"),
    ("ling", "ling", "sq-96"),
)


def strata_root(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw if "://" in raw else "http://" + raw)
    if not parsed.scheme or not parsed.hostname:
        return ""
    port = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{parsed.hostname}{port}"


def looks_like_strata_health(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    keys = {str(key).lower() for key in payload}
    if "strata" in keys or payload.get("engine") == "strata":
        return True
    if "loaded" in keys and ("model" in keys or "status" in keys or "ready" in keys):
        # llama.cpp /health is usually {"status":"ok"} without loaded.
        if payload.get("status") in {"ok", "healthy", "ready", "loading"} or "loaded" in payload:
            return "slots" not in keys or "engine" in keys or "loaded" in payload
    return bool(keys & _STRATA_HEALTH_KEYS) and "default_generation_settings" not in keys


def looks_like_strata_status(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    keys = {str(key).lower() for key in payload}
    return bool({"loaded", "auto_load", "engine"} & keys) and (
        "strata" in keys or "loaded" in keys
    )


def fingerprint_strata(host: str, port: int, *, timeout: float = 1.5) -> bool:
    root = f"http://{host}:{port}"
    for path, checker in (("/health", looks_like_strata_health), ("/v1/status", looks_like_strata_status)):
        try:
            response = httpx.get(root + path, timeout=timeout)
            if response.is_success and checker(response.json()):
                return True
        except Exception:
            continue
    try:
        props = httpx.get(root + "/props", timeout=timeout)
        if props.is_success:
            data = props.json() or {}
            if isinstance(data, dict) and (
                data.get("engine") == "strata"
                or "strata" in json.dumps(data.get("model_path") or "").lower()
            ):
                return True
    except Exception:
        pass
    return False


def infer_strata_family(model_name: str) -> tuple[str, str]:
    haystack = (model_name or "").lower()
    for needle, family, quant in _FAMILY_HINTS:
        if needle in haystack:
            return family, quant
    return "qwen", "iq3_xxs"


def build_strata_launch_cmd(
    *,
    model_name: str,
    port: int | str = 8080,
    context: str = "32k",
    family: str = "",
    quant: str = "",
    model_path: str = "",
    vision: str = "off",
    parallel: str = "",
) -> str:
    inferred_family, inferred_quant = infer_strata_family(model_name)
    family = (family or inferred_family).strip() or inferred_family
    quant = (quant or inferred_quant).strip() or inferred_quant
    parts = ["strata", "launch", "--yes", "--no-tui", "--port", str(port), "--context", str(context or "32k")]
    if model_path:
        parts.extend(["--model-path", model_path])
    else:
        parts.extend(["--family", family, "--model", quant])
    if vision:
        parts.extend(["--vision", vision])
    if parallel and str(parallel).isdigit():
        parts.extend(["--parallel", str(parallel)])
    return " ".join(shlex.quote(part) if i and not re.fullmatch(r"[A-Za-z0-9_./:=+-]+", part) else part for i, part in enumerate(parts))


def fetch_json(url: str, *, timeout: float = 2.0, headers: Optional[dict] = None) -> Optional[dict]:
    try:
        response = httpx.get(url, timeout=timeout, headers=headers or {})
        if not response.is_success:
            return None
        data = response.json()
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def strata_status(base_url: str, *, api_key: str = "") -> dict[str, Any]:
    root = strata_root(base_url)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    health = fetch_json(root + "/health", headers=headers) or {}
    status = fetch_json(root + "/v1/status", headers=headers) or fetch_json(root + "/status", headers=headers) or {}
    metrics = fetch_json(root + "/metrics", headers=headers) or {}
    slots = fetch_json(root + "/slots", headers=headers)
    loaded = health.get("loaded")
    if loaded is None:
        loaded = status.get("loaded")
    return {
        "ok": bool(health or status),
        "engine": "strata",
        "loaded": loaded,
        "busy": bool(status.get("busy") or health.get("busy")),
        "model": status.get("model") or health.get("model") or "",
        "context": status.get("context") or health.get("n_ctx"),
        "health": health,
        "status": status,
        "metrics": _compact_metrics(metrics),
        "slots": slots if isinstance(slots, list) else (slots or {}).get("slots") if isinstance(slots, dict) else [],
    }


def llama_cpp_status(base_url: str, *, api_key: str = "") -> dict[str, Any]:
    root = strata_root(base_url)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    health = fetch_json(root + "/health", headers=headers) or {}
    props = fetch_json(root + "/props", headers=headers) or {}
    slots = fetch_json(root + "/slots", headers=headers)
    metrics_text = ""
    try:
        response = httpx.get(root + "/metrics", timeout=2.0, headers=headers)
        if response.is_success:
            metrics_text = response.text[:8000]
    except Exception:
        metrics_text = ""
    slot_list = slots if isinstance(slots, list) else []
    busy = any(isinstance(slot, dict) and slot.get("is_processing") for slot in slot_list)
    n_ctx = None
    settings = props.get("default_generation_settings") if isinstance(props, dict) else None
    if isinstance(settings, dict):
        n_ctx = settings.get("n_ctx")
    return {
        "ok": bool(health or props),
        "engine": "llamacpp",
        "loaded": bool(props or health),
        "busy": busy,
        "model": props.get("model_path") or "",
        "context": n_ctx,
        "health": health,
        "props": {"n_ctx": n_ctx, "total_slots": props.get("total_slots")},
        "metrics": _parse_prometheus(metrics_text),
        "slots": slot_list,
    }


def serve_status(base_url: str, *, api_key: str = "", engine: str = "") -> dict[str, Any]:
    engine = (engine or "").strip().lower()
    if engine == "strata" or (not engine and fingerprint_strata_url(base_url)):
        return strata_status(base_url, api_key=api_key)
    return llama_cpp_status(base_url, api_key=api_key)


def fingerprint_strata_url(base_url: str) -> bool:
    root = strata_root(base_url)
    if root in _STRATA_URL_CACHE:
        return _STRATA_URL_CACHE[root]
    parsed = urlparse(root)
    if not parsed.hostname:
        return False
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    found = fingerprint_strata(parsed.hostname, port)
    _STRATA_URL_CACHE[root] = found
    return found


def unload_model(base_url: str, *, api_key: str = "", engine: str = "") -> dict[str, Any]:
    root = strata_root(base_url)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    engine = (engine or "").strip().lower()
    if engine == "strata" or fingerprint_strata_url(base_url):
        try:
            response = httpx.post(root + "/unload", json={}, headers=headers, timeout=10.0)
            return {"ok": response.is_success, "status": response.status_code, "engine": "strata"}
        except Exception as exc:
            return {"ok": False, "error": str(exc), "engine": "strata"}
    return {"ok": False, "error": "idle unload for llama.cpp stops the Cookbook serve", "engine": "llamacpp"}


def check_tool_call(base_url: str, model: str, *, api_key: str = "", timeout: float = 30.0) -> dict[str, Any]:
    """Send one prompt and one declared tool call the way an agent client would."""
    root = strata_root(base_url)
    url = root + "/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model or "local",
        "messages": [{"role": "user", "content": "Call the ping tool with value ok. Do not answer in text."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "ping",
                    "description": "Return the provided value.",
                    "parameters": {
                        "type": "object",
                        "properties": {"value": {"type": "string"}},
                        "required": ["value"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "max_tokens": 64,
        "temperature": 0,
        "stream": False,
    }
    try:
        response = httpx.post(url, json=payload, headers=headers, timeout=timeout)
    except Exception as exc:
        return {"ok": False, "prompt_ok": False, "tool_ok": False, "error": str(exc)}
    if not response.is_success:
        return {
            "ok": False,
            "prompt_ok": False,
            "tool_ok": False,
            "error": f"HTTP {response.status_code}",
            "body": response.text[:500],
        }
    try:
        data = response.json()
    except Exception:
        return {"ok": False, "prompt_ok": False, "tool_ok": False, "error": "invalid JSON"}
    choice = ((data.get("choices") or [{}])[0]) if isinstance(data, dict) else {}
    message = choice.get("message") or {}
    tool_calls = message.get("tool_calls") or []
    content = message.get("content") or ""
    tool_ok = False
    tool_name = ""
    if isinstance(tool_calls, list) and tool_calls:
        first = tool_calls[0] if isinstance(tool_calls[0], dict) else {}
        tool_name = ((first.get("function") or {}).get("name") or first.get("name") or "")
        tool_ok = tool_name == "ping"
    prompt_ok = bool(content) or tool_ok or bool(message.get("reasoning_content"))
    return {
        "ok": bool(prompt_ok and tool_ok),
        "prompt_ok": prompt_ok,
        "tool_ok": tool_ok,
        "tool_name": tool_name,
        "finish_reason": choice.get("finish_reason"),
    }


def _compact_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    if not metrics:
        return {}
    keys = (
        "live_tok_s",
        "prompt_tok_s",
        "gpu_util",
        "vram_used_bytes",
        "ram_used_bytes",
        "queue",
        "ttft_ms",
        "requests_running",
        "requests_waiting",
    )
    out = {key: metrics[key] for key in keys if key in metrics}
    if not out:
        # Keep a few top-level numeric facts without dumping the whole payload.
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and len(out) < 12:
                out[str(key)] = value
    return out


def _parse_prometheus(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not text:
        return out
    wanted = {
        "llamacpp:prompt_tokens_total": "prompt_tokens_total",
        "llamacpp:tokens_predicted_total": "tokens_predicted_total",
        "llamacpp:requests_processing": "requests_processing",
        "llamacpp:requests_deferred": "requests_waiting",
        "llamacpp:n_busy_slots_per_decode": "busy_slots",
    }
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, value = line.partition(" ")
        key = wanted.get(name.split("{", 1)[0])
        if not key:
            continue
        try:
            out[key] = float(value)
        except ValueError:
            continue
    return out
