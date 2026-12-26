"""Idle unload loop for local Strata and Cookbook llama.cpp serves."""
from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)

_TASK: asyncio.Task | None = None


async def _loop() -> None:
    from src.local_model_ops import idle_unload_seconds
    from src.strata_runtime import fingerprint_strata_url, unload_model

    while True:
        await asyncio.sleep(30)
        timeout = idle_unload_seconds()
        if timeout <= 0:
            continue
        try:
            from core.database import ModelEndpoint, SessionLocal
        except Exception:
            continue
        db = SessionLocal()
        try:
            rows = db.query(ModelEndpoint).filter(ModelEndpoint.is_enabled == True).all()  # noqa: E712
            endpoints = [
                {
                    "url": row.base_url,
                    "kind": row.endpoint_kind,
                    "session": getattr(row, "cookbook_serve_session_id", None),
                    "key": "",
                }
                for row in rows
                if (row.model_type or "llm") != "image"
            ]
        except Exception as exc:
            logger.debug("idle unload endpoint scan failed: %s", exc)
            endpoints = []
        finally:
            db.close()

        for endpoint in endpoints:
            url = endpoint["url"] or ""
            from src.local_model_ops import idle_seconds
            waited = idle_seconds(url)
            if waited is None or waited < timeout:
                continue
            try:
                if endpoint["kind"] == "strata" or fingerprint_strata_url(url):
                    result = unload_model(url, engine="strata")
                    logger.info("idle unload strata %s -> %s", url, result.get("ok"))
                elif endpoint.get("session"):
                    _stop_local_serve_session(str(endpoint["session"]))
                    logger.info("idle stop llama.cpp serve %s", endpoint["session"])
            except Exception as exc:
                logger.warning("idle unload failed for %s: %s", url, exc)


def _stop_local_serve_session(session_id: str) -> None:
    import re
    import subprocess

    if not re.fullmatch(r"cookbook-[0-9a-f]{8}", session_id or ""):
        return
    subprocess.run(
        ["tmux", "kill-session", "-t", session_id],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=8,
    )


def start_idle_unload_monitor() -> asyncio.Task:
    global _TASK
    if _TASK is None or _TASK.done():
        _TASK = asyncio.create_task(_loop())
    return _TASK
