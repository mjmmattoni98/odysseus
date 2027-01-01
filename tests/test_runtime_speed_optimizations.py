"""Regression tests for runtime speed optimizations (local thinking, canonical KV-cache stability, startup & hot-path fixes)."""
from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace

import pytest

from src import llm_core
from src.model_profiles import supports_user_thinking_toggle


class _FakeStreamResp:
    status_code = 200

    async def aiter_lines(self):
        yield json.dumps({"message": {"content": "ok"}, "done": True})

    async def aread(self):
        return b""


class _FakeOpenAIStreamResp:
    status_code = 200

    async def aiter_lines(self):
        yield "data: " + json.dumps({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]})
        yield "data: [DONE]"

    async def aread(self):
        return b""


class _FakeStreamCtx:
    def __init__(self, resp):
        self._resp = resp

    async def __aenter__(self):
        return self._resp

    async def __aexit__(self, *args):
        return False


class _FakePostResp:
    status_code = 200
    is_success = True
    text = ""

    def __init__(self, data):
        self._data = data

    def json(self):
        return self._data


class _CapturingClient:
    def __init__(self, *, native: bool = True):
        self.payload = None
        self._native = native

    def stream(self, method, url, **kw):
        self.payload = kw.get("json") or {}
        return _FakeStreamCtx(_FakeStreamResp() if self._native else _FakeOpenAIStreamResp())

    async def post(self, url, **kw):
        self.payload = kw.get("json") or {}
        data = (
            {"message": {"content": "ok"}}
            if self._native
            else {"choices": [{"message": {"content": "ok"}}]}
        )
        return _FakePostResp(data)


@pytest.fixture
def hermetic_llm(monkeypatch):
    import src.ollama_capabilities as oc

    oc.reset_cache()
    monkeypatch.setattr("src.ollama_capabilities.supports_thinking", lambda url, model: True)
    monkeypatch.setattr(llm_core, "_ollama_thinking_effort", lambda: "auto")
    monkeypatch.setattr(llm_core, "_is_host_dead", lambda u: False)
    monkeypatch.setattr(llm_core, "note_model_activity", lambda *a, **k: None)
    monkeypatch.setattr(llm_core, "_clear_host_dead", lambda *a, **k: None)
    monkeypatch.setattr(llm_core, "get_context_length", lambda u, m: 32768)
    monkeypatch.setattr(llm_core, "_local_model_gate_enabled", lambda: False)
    llm_core._response_cache.clear()
    yield oc
    oc.reset_cache()
    llm_core._response_cache.clear()


# ---------------------------------------------------------------------------
# Group 1: Local thinking_mode & reasoning_effort forwarding
# ---------------------------------------------------------------------------

def test_native_ollama_stream_honors_thinking_mode_off_and_on(monkeypatch, hermetic_llm):
    url = "http://127.0.0.1:11434/api/chat"
    client = _CapturingClient(native=True)
    monkeypatch.setattr(llm_core, "_get_http_client", lambda: client)

    async def run(mode):
        return [c async for c in llm_core.stream_llm(
            url, "gemma4:26b", [{"role": "user", "content": "hi"}], thinking_mode=mode,
        )]

    asyncio.run(run("off"))
    assert client.payload["think"] is False

    asyncio.run(run("on"))
    assert client.payload["think"] is True

    asyncio.run(run(None))
    assert "think" not in client.payload


def test_native_ollama_nonstream_honors_thinking_mode_off(monkeypatch, hermetic_llm):
    url = "http://127.0.0.1:11434"
    client = _CapturingClient(native=True)
    monkeypatch.setattr(llm_core, "_get_http_client", lambda: client)

    result = asyncio.run(llm_core.llm_call_async(
        url, "gemma4:26b", [{"role": "user", "content": "title"}],
        max_tokens=64, thinking_mode="off",
    ))
    assert result == "ok"
    assert client.payload["think"] is False


def test_ollama_gpt_oss_thinking_values_clamp_off_to_low(monkeypatch, hermetic_llm):
    url = "http://127.0.0.1:11434"
    hermetic_llm._thinking_values[("http://127.0.0.1:11434", "gpt-oss:20b")] = ("low", "medium", "high")
    hermetic_llm._thinking_defaults[("http://127.0.0.1:11434", "gpt-oss:20b")] = "medium"

    # Explicit utility think=False or local_thinking_effort="off" clamps safely to "low".
    off_payload = llm_core._build_ollama_payload(
        "gpt-oss:20b", [{"role": "user", "content": "hi"}], 0.2, 64,
        url=url, think=False,
    )
    assert off_payload["think"] == "low"

    # Models without a UI thinking toggle (e.g. gpt-oss, phi4-reasoning, cogito)
    # must NOT be forced off by chat_routes' clamped thinking_mode="off" under auto.
    auto_clamped = llm_core._build_ollama_payload(
        "gpt-oss:20b", [{"role": "user", "content": "hi"}], 0.2, 64,
        url=url, thinking_mode="off",
    )
    assert "think" not in auto_clamped

    phi_clamped = llm_core._build_ollama_payload(
        "phi4-reasoning:14b", [{"role": "user", "content": "hi"}], 0.2, 64,
        url=url, thinking_mode="off",
    )
    assert "think" not in phi_clamped

    # Explicit utility think=False still turns off phi4-reasoning.
    phi_utility = llm_core._build_ollama_payload(
        "phi4-reasoning:14b", [{"role": "user", "content": "title"}], 0.2, 64,
        url=url, think=False,
    )
    assert phi_utility["think"] is False

    # Models in the toggle list (including ornith) honor thinking_mode="off"/"on".
    assert supports_user_thinking_toggle("ornith-1.5:9b") is True
    ornith_off = llm_core._build_ollama_payload(
        "ornith-1.5:9b", [{"role": "user", "content": "hi"}], 0.2, 64,
        url=url, thinking_mode="off",
    )
    assert ornith_off["think"] is False


def test_ollama_v1_stream_honors_thinking_mode_off_and_on(monkeypatch, hermetic_llm):
    url = "http://127.0.0.1:11434/v1/chat/completions"
    client = _CapturingClient(native=False)
    monkeypatch.setattr(llm_core, "_get_http_client", lambda: client)

    async def run(mode):
        return [c async for c in llm_core.stream_llm(
            url, "gemma4:26b", [{"role": "user", "content": "hi"}], thinking_mode=mode,
        )]

    asyncio.run(run("off"))
    assert client.payload["reasoning_effort"] == "none"
    assert "think" not in client.payload

    asyncio.run(run("on"))
    assert "think" not in client.payload
    assert "reasoning_effort" not in client.payload


def test_qwen4_and_nemotron_thinking_and_reasoning_effort_on_llamacpp(monkeypatch, hermetic_llm):
    assert llm_core._supports_thinking("qwen4-35b-a3b") is True
    assert supports_user_thinking_toggle("qwen4-35b-a3b") is True
    assert llm_core._supports_thinking("nemotron-3.5-bolt:e4b") is True
    assert supports_user_thinking_toggle("nemotron-3.5-bolt:e4b") is True

    url = "http://127.0.0.1:8080/v1/chat/completions"
    monkeypatch.setattr(hermetic_llm, "_probe_version", lambda root, timeout: None)
    monkeypatch.setattr(hermetic_llm, "_registered_kind", lambda u: None)
    client = _CapturingClient(native=False)
    monkeypatch.setattr(llm_core, "_get_http_client", lambda: client)

    async def run_stream():
        return [c async for c in llm_core.stream_llm(
            url, "qwen4-35b-a3b", [{"role": "user", "content": "hi"}],
            thinking_mode="off", reasoning_effort="low",
        )]

    asyncio.run(run_stream())
    assert client.payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert client.payload["reasoning_effort"] == "low"

    # Non-streaming think=False disables Qwen4 thinking and is not clobbered by reasoning_effort.
    asyncio.run(llm_core.llm_call_async(
        url, "qwen4-35b-a3b", [{"role": "user", "content": "extract"}],
        think=False, reasoning_effort="high",
    ))
    assert client.payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in client.payload


# ---------------------------------------------------------------------------
# Group 2: Canonical local tool budgeting & KV-cache prefix stability
# ---------------------------------------------------------------------------

def test_canonical_local_contract_is_budgeted_and_sticky(monkeypatch):
    from src.agent_runtime import tool_planning
    from src.turn_contract import TurnContract

    tool_planning.sticky_tool_sets.clear()
    monkeypatch.setattr(tool_planning, "is_local_tool_route", lambda url: "127.0.0.1" in url)

    def _schema(name, pad=400):
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": f"Tool {name}. " + ("x" * pad),
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
            },
        }

    names = [
        "app_api", "ask_user", "bash", "edit_file", "get_weather", "grep",
        "list_cached_models", "list_cookbook_servers", "list_downloads",
        "list_serve_presets", "list_served_models", "list_sessions",
        "manage_calendar", "manage_documents", "manage_memory", "manage_notes",
        "manage_skills", "manage_tasks", "manage_tokens", "manage_webhooks",
        "pdf_extract", "python", "read_file", "resolve_contact",
        "search_chats", "search_hf_models", "tail_serve_output",
        "transcribe_media", "web_fetch", "web_search", "write_file", "youtube_tool",
    ]
    schemas = [_schema(n) for n in names]
    contract = TurnContract(
        frozenset(), frozenset(), frozenset(names), frozenset(names), frozenset(),
        tuple(json.dumps(s) for s in schemas),
        selection_mode="canonical",
    )

    first = tool_planning.plan_route_tool_schemas(
        schemas,
        endpoint_url="http://127.0.0.1:11434/api/chat",
        model="qwen3.8:27b",
        owner="alice",
        session_id="s-kv",
        context_window=32768,
        ranks={"write_file": tool_planning.TOOL_RANK_CORE, "read_file": tool_planning.TOOL_RANK_CORE},
        contract=contract,
    )
    first_names = [s["function"]["name"] for s in first]
    assert len(first_names) < len(names)
    assert len(first_names) <= tool_planning.LOCAL_TOOL_SCHEMA_COUNT_CEILING
    assert "write_file" in first_names and "read_file" in first_names
    assert "ask_user" in first_names and "manage_memory" in first_names

    # Second turn with same inputs produces a byte-identical prefix; adding a newly
    # hinted tool appends it without reshuffling earlier sticky tools.
    second = tool_planning.plan_route_tool_schemas(
        schemas,
        endpoint_url="http://127.0.0.1:11434/api/chat",
        model="qwen3.8:27b",
        owner="alice",
        session_id="s-kv",
        context_window=32768,
        ranks={"write_file": tool_planning.TOOL_RANK_CORE, "read_file": tool_planning.TOOL_RANK_CORE},
        contract=contract,
    )
    assert [s["function"]["name"] for s in second] == first_names

    # Cloud routes remain uncapped.
    cloud = tool_planning.plan_route_tool_schemas(
        schemas,
        endpoint_url="https://api.openai.com/v1/chat/completions",
        model="gpt-5",
        owner="alice",
        session_id="s-kv",
        context_window=32768,
        contract=contract,
    )
    assert len(cloud) == len(names)
    tool_planning.sticky_tool_sets.clear()


def test_local_mail_lookup_and_ordered_change_fit_without_expanding_the_menu():
    from src.agent_runtime import tool_planning

    names = ["ask_user", "manage_memory", "send_email", "archive_email", "reply_to_email",
             "unsubscribe_email", "search_emails", "list_emails", "delete_email", "bulk_email"]
    schemas = [{"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
               for name in names]

    def menu(text):
        planned = tool_planning.plan_route_tool_schemas(
            schemas, endpoint_url="http://127.0.0.1:8080/v1", model="local", context_window=4096,
            contract=SimpleNamespace(selection_mode="canonical"), request_text=text,
            relevant_tools={"search_emails"}, ranks={name: tool_planning.TOOL_RANK_REQUESTED for name in names[2:6]},
        )
        return {schema["function"]["name"] for schema in planned}

    chosen = menu("Find the deals emails and delete them.")
    assert len(chosen) <= tool_planning.SMALL_CONTEXT_TOOL_COUNT_CEILING
    assert {"ask_user", "manage_memory", "search_emails", "delete_email", "bulk_email"} <= chosen
    assert "search_emails" not in menu("Send a message to the team.")


def test_consolidate_system_messages_preserves_prefix_on_mid_turn_notes():
    messages = [
        {"role": "system", "content": "Safety policy"},
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "Search for X"},
        {"role": "assistant", "content": "Checking..."},
        {"role": "system", "content": "Mid-turn follow-up hint"},
    ]
    out = llm_core._consolidate_system_messages(messages)
    assert out[0] == {"role": "system", "content": "Safety policy\n\nSystem prompt"}
    assert [m["role"] for m in out] == ["system", "user", "assistant", "user"]
    assert out[-1]["content"] == "Mid-turn follow-up hint"


def test_llm_call_merges_converted_mid_turn_system_note_into_adjacent_user(monkeypatch, hermetic_llm):
    captured = {}

    def fake_post(url, headers, **kw):
        captured["payload"] = kw.get("json") or {}
        return _FakePostResp({"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(llm_core, "httpx_post_kimi_aware", fake_post)
    result = llm_core.llm_call(
        "http://127.0.0.1:8080/v1/chat/completions",
        "gemma4:26b",
        [
            {"role": "system", "content": "System anchor"},
            {"role": "user", "content": "First user message"},
            {"role": "system", "content": "Mid-turn correction note"},
        ],
    )
    assert result == "ok"
    sent_messages = captured["payload"]["messages"]
    assert [m["role"] for m in sent_messages] == ["system", "user"]
    assert sent_messages[0]["content"] == "System anchor"
    assert "First user message" in sent_messages[1]["content"]
    assert "Mid-turn correction note" in sent_messages[1]["content"]


def test_compact_profile_system_prompt_is_static_and_clock_is_late_user_note():
    from src.agent_runtime.canonical_profiles import WRAPPED_COMPACT_PROFILE

    options = {
        "model": "odysseus-qwen3.5-heretic-trial55-base",
        "endpoint_url": "http://127.0.0.1:8080/v1/chat/completions",
        "messages": [{"role": "user", "content": "What day is it?"}],
    }
    raw_history = [{"role": "user", "content": "What day is it?"}]

    prepared_a, _, _ = WRAPPED_COMPACT_PROFILE.prepare(options, [], raw_history, owner="alice")
    prepared_b, _, _ = WRAPPED_COMPACT_PROFILE.prepare(options, [], raw_history, owner="alice")

    # System prompt at token 0 is byte-identical across turns (no live timestamp).
    assert prepared_a[0] == prepared_b[0]
    assert "Current UTC date and time:" not in prepared_a[0]["content"]
    # Live UTC clock arrives as a late user-role note right before the latest user message.
    assert prepared_a[-1]["content"] == "What day is it?"
    assert prepared_a[-2]["role"] == "user"
    assert prepared_a[-2]["content"].startswith("Current UTC date and time:")

    # Non-user-terminated continuation histories must not gain a trailing clock user turn.
    tail_history = [
        {"role": "user", "content": "Run check"},
        {"role": "assistant", "content": "Done."},
    ]
    prepared_tail, _, _ = WRAPPED_COMPACT_PROFILE.prepare(options, [], tail_history, owner="alice")
    assert prepared_tail[-1]["role"] == "assistant"
    assert not any("Current UTC date and time:" in str(m.get("content", "")) for m in prepared_tail)


# ---------------------------------------------------------------------------
# Group 4 & 5: Persona memory workload, FastEmbed singleton, accumulators, workspace guard
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_update_persona_memory_uses_utility_workload_and_disables_thinking(monkeypatch):
    from services.memory import memory_extractor

    calls = []

    async def fake_llm(url, model, messages, **kwargs):
        calls.append(kwargs)
        return "Updated continuity."

    monkeypatch.setattr(llm_core, "llm_call_async", fake_llm)
    preset = SimpleNamespace(
        get_persona_memory=lambda name: "Old continuity.",
        update_persona_memory=lambda name, text: True,
    )
    sess = SimpleNamespace(
        owner="alice",
        get_context_messages=lambda: [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ],
    )
    await memory_extractor.update_persona_memory(
        sess, preset, "Mentor", "http://127.0.0.1:11434", "gemma4:26b", {},
    )
    assert len(calls) == 1
    assert calls[0]["workload"] == "utility"
    assert calls[0]["think"] is False
    assert calls[0]["thinking_mode"] == "off"

    # When utility effort is configured, update_persona_memory honors it instead of forcing think=False.
    import src.utility_effort as utility_effort

    calls.clear()
    monkeypatch.setattr(utility_effort, "effort_for_call", lambda *a, **k: "low")
    await memory_extractor.update_persona_memory(
        sess, preset, "Mentor", "http://127.0.0.1:11434", "gemma4:26b", {},
    )
    assert len(calls) == 1
    assert calls[0]["workload"] == "utility"
    assert calls[0]["think"] is None
    assert calls[0]["thinking_mode"] is None
    assert calls[0]["reasoning_effort"] == "low"


def test_fastembed_singleton_and_custom_lane_never_loads_fastembed(monkeypatch):
    import src.embedding_lanes as lanes
    import src.embeddings as embeddings

    embeddings.reset_http_embed_state()
    embeddings.reset_fastembed_cache()
    fast_inits = []

    class DownHTTP:
        def __init__(self, url=None, model=None, api_key=None):
            pass

        def get_sentence_embedding_dimension(self):
            raise RuntimeError("offline")

    class CountingFastEmbed:
        def __init__(self, model=None):
            fast_inits.append(model)
            self.model = model or "mini"
            self.url = "local://fastembed"

        def get_sentence_embedding_dimension(self):
            return 384

    monkeypatch.setattr(embeddings, "EmbeddingClient", DownHTTP)
    monkeypatch.setattr(embeddings, "FastEmbedClient", CountingFastEmbed)

    with pytest.raises(RuntimeError, match="HTTP embedding lane unavailable"):
        lanes._build_custom_client()
    assert fast_inits == []

    first = lanes._build_fastembed_client()
    second = lanes._build_fastembed_client()
    assert first is second
    assert len(fast_inits) == 1
    embeddings.reset_http_embed_state()
    embeddings.reset_fastembed_cache()

    # Concurrent first callers serialize creation and still load FastEmbed only once.
    import threading
    import time as _time

    fast_inits.clear()
    barrier = threading.Barrier(3)

    class SlowCountingFastEmbed(CountingFastEmbed):
        def __init__(self, model=None):
            _time.sleep(0.05)
            super().__init__(model=model)

    monkeypatch.setattr(embeddings, "FastEmbedClient", SlowCountingFastEmbed)
    results = []

    def worker():
        barrier.wait()
        results.append(lanes._build_fastembed_client())

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert len(results) == 3
    assert results[0] is results[1] is results[2]
    assert len(fast_inits) == 1
    embeddings.reset_http_embed_state()
    embeddings.reset_fastembed_cache()


def test_outcome_reader_handles_crlf_split_across_chunks():
    from src.agent_runtime.outcome import OutcomeReader

    reader = OutcomeReader()
    reader.feed('data: {"delta": "hello"}\r\n\r')
    reader.feed('\ndata: {"delta": " world"}\r\n\r\n')
    reader.feed('data: [DONE]\r\n\r\n')
    outcome = reader.finish()
    assert outcome.answer == "hello world"
    assert reader._malformed is False


def test_text_accumulators_on_candidate_round_outcome_and_render_state():
    from routes.chat_routes import _AgentRenderState
    from src.agent_runtime.canonical_provider import CandidateRound
    from src.agent_runtime.outcome import OutcomeReader

    round_state = CandidateRound()
    reader = OutcomeReader()
    render = _AgentRenderState()
    for i in range(2500):
        piece = f"t{i} "
        frame = f'data: {json.dumps({"delta": piece})}\n\n'
        round_state.observe(frame)
        reader.feed(frame)
        render.consume({"delta": piece})

    expected = "".join(f"t{i} " for i in range(2500))
    assert round_state.text == expected
    assert reader.outcome.answer == expected
    assert render.content == expected


def test_guard_launch_workspace_scandir_preserves_security_checks(tmp_path, monkeypatch):
    from src import constants
    from src.agent_runtime.process_resources import guard_launch_workspace
    from src.agent_runtime.resources import FilesystemRoot, ResourceIdentityError

    clean = tmp_path / "clean"
    (clean / "sub").mkdir(parents=True)
    (clean / "sub" / "hello.txt").write_text("ok")
    guard_launch_workspace(FilesystemRoot.seal(clean))

    # Sensitive subdirectory inside workspace must still be rejected.
    ssh_dir = tmp_path / "with_ssh"
    (ssh_dir / ".ssh").mkdir(parents=True)
    with pytest.raises(ResourceIdentityError):
        guard_launch_workspace(FilesystemRoot.seal(ssh_dir))

    # Hardlink to a sensitive file must still be rejected.
    secret_dir = tmp_path / "outside"
    secret_dir.mkdir()
    secret_file = secret_dir / "settings.json"
    monkeypatch.setattr(constants, "SETTINGS_FILE", str(secret_file))
    secret_file.write_text("{}")
    hardlink_ws = tmp_path / "with_hardlink"
    hardlink_ws.mkdir()
    os.link(secret_file, hardlink_ws / "innocent.txt")
    with pytest.raises(ResourceIdentityError):
        guard_launch_workspace(FilesystemRoot.seal(hardlink_ws))


def test_guard_launch_workspace_catches_control_dir_outside_data_dir(tmp_path, monkeypatch):
    from src import bg_jobs
    from src.agent_runtime.process_resources import guard_launch_workspace
    from src.agent_runtime.resources import FilesystemRoot, ResourceIdentityError

    # A workspace placed inside a custom control directory outside DATA_DIR
    # must still be rejected by subdirectory checks.
    custom_jobs = tmp_path / "external_jobs_dir"
    nested_ws = custom_jobs / "tenant_workspace"
    (nested_ws / "sub").mkdir(parents=True)
    monkeypatch.setattr(bg_jobs, "_JOBS_DIR", str(custom_jobs))
    with pytest.raises(ResourceIdentityError):
        guard_launch_workspace(FilesystemRoot.seal(nested_ws))
