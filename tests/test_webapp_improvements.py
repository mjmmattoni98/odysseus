"""Tests for backend performance tuning and frontend UX/command-palette modules."""

from datetime import datetime, timedelta
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from core.database import Base, ChatMessage as DbChatMessage, Session as DbSession
from src import session_search

_REPO = Path(__file__).resolve().parent.parent
_HAS_NODE = shutil.which("node") is not None


def _memory_fts_db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    db.connection().exec_driver_sql(
        """
        CREATE VIRTUAL TABLE chat_messages_fts USING fts5(
            content,
            message_id UNINDEXED,
            session_id UNINDEXED,
            role UNINDEXED
        )
        """
    )
    return db


def test_sqlite_engine_applies_wal_performance_pragmas(tmp_path):
    db_file = tmp_path / "perf.db"
    engine = create_engine(f"sqlite:///{db_file}")
    try:
        with engine.connect() as conn:
            journal_mode = conn.execute(text("PRAGMA journal_mode")).scalar()
            synchronous = conn.execute(text("PRAGMA synchronous")).scalar()
            temp_store = conn.execute(text("PRAGMA temp_store")).scalar()
            cache_size = conn.execute(text("PRAGMA cache_size")).scalar()
        assert str(journal_mode).lower() == "wal"
        assert int(synchronous) == 1  # NORMAL
        assert int(temp_store) == 2   # MEMORY
        assert int(cache_size) == -16000
    finally:
        engine.dispose()


def test_session_search_skips_like_scan_when_fts_fills_limit(monkeypatch):
    db = _memory_fts_db()
    try:
        base = datetime(2026, 12, 5, 8, 0, 0)
        db.add(DbSession(id="s1", name="Perf", endpoint_url="http://x", model="m", owner="alice", archived=False))
        for i in range(5):
            mid = f"m{i}"
            body = f"Message {i} mentions vulkan acceleration"
            db.add(DbChatMessage(id=mid, session_id="s1", role="assistant", content=body, timestamp=base + timedelta(seconds=i)))
            db.connection().exec_driver_sql(
                "INSERT INTO chat_messages_fts(content, message_id, session_id, role) VALUES (?, ?, ?, ?)",
                (body, mid, "s1", "assistant"),
            )
        db.commit()

        like_called = False
        orig_like = session_search._search_like

        def spy_like(*args, **kwargs):
            nonlocal like_called
            like_called = True
            return orig_like(*args, **kwargs)

        monkeypatch.setattr(session_search, "_search_like", spy_like)

        # When FTS5 fills `limit`, full-table LIKE scan must be skipped
        results = session_search.search_session_messages("vulkan", limit=3, owner="alice", context_messages=0, db=db)
        assert len(results) == 3
        assert like_called is False

        # When FTS5 returns fewer than `limit`, LIKE top-up still runs
        results_more = session_search.search_session_messages("vulkan", limit=10, owner="alice", context_messages=0, db=db)
        assert len(results_more) == 5
        assert like_called is True
    finally:
        db.close()


def _load_revalidating_static():
    import ast
    from fastapi.staticfiles import StaticFiles

    app_path = _REPO / "app.py"
    tree = ast.parse(app_path.read_text(encoding="utf-8"), filename=str(app_path))
    wanted = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if "_CACHEABLE_STATIC_ASSET_EXTS" in names:
                wanted.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "_RevalidatingStatic":
            wanted.append(node)
    ns = {"StaticFiles": StaticFiles}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(app_path), "exec"), ns)
    return ns["_RevalidatingStatic"]


def test_revalidating_static_sets_cache_control_by_asset_type(tmp_path):
    from fastapi import FastAPI

    _RevalidatingStatic = _load_revalidating_static()

    (tmp_path / "mod.js").write_text("export const x = 1;", encoding="utf-8")
    (tmp_path / "font.woff2").write_bytes(b"wOF2dummy")

    mini = FastAPI()
    mini.mount("/static", _RevalidatingStatic(directory=str(tmp_path)), name="static")
    client = TestClient(mini)

    r_js = client.get("/static/mod.js")
    assert r_js.status_code == 200
    assert r_js.headers.get("cache-control") == "no-cache"

    r_font = client.get("/static/font.woff2")
    assert r_font.status_code == 200
    assert "max-age=604800" in (r_font.headers.get("cache-control") or "")

    r_missing = client.get("/static/missing.woff2")
    assert r_missing.status_code == 404
    assert "max-age=604800" not in (r_missing.headers.get("cache-control") or "")


def test_api_search_defaults_to_zero_context_and_honors_context_param(monkeypatch):
    from fastapi import FastAPI
    from routes import chat_routes

    seen_calls = []

    def fake_search(q, *, limit=20, owner=None, context_messages=1, **kwargs):
        seen_calls.append({"q": q, "limit": limit, "context_messages": context_messages})
        return []

    monkeypatch.setattr(chat_routes, "search_session_messages", fake_search)
    monkeypatch.setattr(chat_routes, "effective_user", lambda _req: "alice")
    monkeypatch.setattr(chat_routes, "require_chat_api_token_scope", lambda: None)

    mini = FastAPI()
    mini.include_router(chat_routes.setup_chat_routes(None, None, None, None, None, None))
    client = TestClient(mini)

    r1 = client.get("/api/search?q=vulkan&limit=10")
    assert r1.status_code == 200
    r2 = client.get("/api/search?q=vulkan&limit=10&context=2")
    assert r2.status_code == 200

    assert seen_calls == [
        {"q": "vulkan", "limit": 10, "context_messages": 0},
        {"q": "vulkan", "limit": 10, "context_messages": 2},
    ]


def test_export_session_handles_unicode_titles_without_latin1_error(monkeypatch):
    from types import SimpleNamespace
    from fastapi import APIRouter, FastAPI
    from routes import session_routes
    from core.models import ChatMessage

    fake_sess = SimpleNamespace(
        name="会話",
        model="qwen3.8:27b",
        history=[ChatMessage("user", "こんにちは"), ChatMessage("assistant", "はい")],
    )
    fake_sm = SimpleNamespace(get_session=lambda _sid: fake_sess)
    monkeypatch.setattr(session_routes, "_verify_session_owner", lambda *_a, **_kw: None)
    monkeypatch.setattr(session_routes, "require_chat_api_token_scope", lambda: None)

    # The module-level router keeps routes from every earlier setup call, and
    # the first registration answers. Start this app from an empty one.
    monkeypatch.setattr(session_routes, "router", APIRouter(prefix=session_routes.router.prefix))

    mini = FastAPI()
    mini.include_router(session_routes.setup_session_routes(fake_sm, {}))
    client = TestClient(mini)

    for fmt in ("md", "json"):
        res = client.get(f"/api/session/s-unicode/export?fmt={fmt}")
        assert res.status_code == 200
        cd = res.headers.get("content-disposition", "")
        cd.encode("latin-1")  # Must be Latin-1 encodable for ASGI headers
        assert f".{fmt}" in cd

    # Long titles (110+ chars) must truncate the title before appending timestamp + extension
    long_sess = SimpleNamespace(
        name="a" * 120,
        model="qwen3.8:27b",
        history=[ChatMessage("user", "hi")],
    )
    fake_sm_long = SimpleNamespace(get_session=lambda _sid: long_sess)
    mini_long = FastAPI()
    mini_long.include_router(session_routes.setup_session_routes(fake_sm_long, {}))
    client_long = TestClient(mini_long)
    for fmt in ("md", "json", "txt", "html"):
        res = client_long.get(f"/api/session/s-long-title/export?fmt={fmt}")
        assert res.status_code == 200
        cd = res.headers.get("content-disposition", "")
        assert cd.endswith(f".{fmt}"), f"Extension stripped in header: {cd}"


def test_history_locate_message_id_returns_exact_offset_or_not_found(monkeypatch, tmp_path):
    from fastapi import FastAPI
    from routes.history import history_routes

    db_file = tmp_path / "history_locate.db"
    engine = create_engine(f"sqlite:///{db_file}")
    Base.metadata.create_all(engine)
    SL = sessionmaker(bind=engine)
    db = SL()
    try:
        base = datetime(2026, 12, 5, 8, 0, 0)
        db.add(DbSession(id="s-long", name="Long", endpoint_url="http://x", model="m", owner="alice", archived=False))
        for i in range(30):
            db.add(DbChatMessage(
                id=f"msg-{i}",
                session_id="s-long",
                role="user" if i % 2 == 0 else "assistant",
                content=f"Turn {i}",
                timestamp=base + timedelta(seconds=i),
                meta_data='{"hidden": true}' if i == 5 else None,
            ))
        db.commit()
    finally:
        db.close()

    try:
        monkeypatch.setattr(history_routes, "SessionLocal", SL)
        monkeypatch.setattr(history_routes, "_verify_session_owner", lambda *_a, **_kw: None)
        monkeypatch.setattr(history_routes, "require_chat_api_token_scope", lambda: None)

        mini = FastAPI()
        mini.include_router(history_routes.setup_history_routes(None))
        client = TestClient(mini)

        found = client.get("/api/history/s-long?limit=1&locate_message_id=msg-3")
        assert found.status_code == 200
        body = found.json()
        assert body["target_found"] is True
        assert body["target_offset"] == 3

        hidden = client.get("/api/history/s-long?limit=1&locate_message_id=msg-5")
        assert hidden.status_code == 200
        body_hidden = hidden.json()
        assert body_hidden["target_found"] is False
        assert body_hidden["target_offset"] is None

        missing = client.get("/api/history/s-long?limit=1&locate_message_id=deleted-id")
        assert missing.status_code == 200
        body_missing = missing.json()
        assert body_missing["target_found"] is False
        assert body_missing["target_offset"] is None
    finally:
        engine.dispose()


@pytest.mark.skipif(not _HAS_NODE, reason="node binary not on PATH")
def test_webapp_improvements_js_behavior():
    result = subprocess.run(
        ["node", "--test", "tests/webappImprovements.test.mjs"],
        cwd=_REPO,
        capture_output=True,
        timeout=30,
        text=True,
    )
    if result.returncode != 0:
        raise AssertionError(
            f"node --test failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
