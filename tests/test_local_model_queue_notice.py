"""A chat waiting behind other calls to the same local model says so."""

import asyncio
import json

import pytest

from src import llm_core

LOCAL = "http://127.0.0.1:8080/v1"


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.setattr(llm_core, "_LOCAL_MODEL_LOCKS", {})
    monkeypatch.setattr(llm_core, "_LOCAL_MODEL_WAITING_FOREGROUND", {})
    monkeypatch.setattr(llm_core, "_LOCAL_MODEL_CURRENT", {})

    async def _inner(*args, **kwargs):
        yield 'data: {"delta": "hi"}\n\n'
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(llm_core, "_stream_llm_inner", _inner)
    return llm_core._LOCAL_MODEL_LOCKS


def _status(chunk):
    data = json.loads(chunk[6:])
    return data["type"] == "context_status" and data["data"]


def test_a_request_behind_a_busy_local_model_is_told_so(gate):
    async def run():
        key = llm_core._local_model_gate_key(llm_core._stream_target_url(LOCAL))
        busy = gate.setdefault(key, asyncio.Lock())
        await busy.acquire()  # another chat is generating
        stream = llm_core.stream_llm(LOCAL, "local-model", [{"role": "user", "content": "hi"}])
        first = await asyncio.wait_for(stream.__anext__(), 1)
        busy.release()
        return first, [chunk async for chunk in stream]

    first, rest = asyncio.run(run())

    assert _status(first) == {
        "stage": "queued",
        "label": "Waiting for the local model (1 request ahead)",
        "ahead": 1,
    }
    assert _status(rest[0])["stage"] == "model_started"
    assert rest[1:] == ['data: {"delta": "hi"}\n\n', "data: [DONE]\n\n"]


def test_an_idle_local_model_and_a_cloud_model_send_no_queue_status(gate):
    async def run(url):
        return [chunk async for chunk in llm_core.stream_llm(url, "m", [{"role": "user", "content": "hi"}])]

    for url in (LOCAL, "https://api.openai.com/v1"):
        assert asyncio.run(run(url)) == ['data: {"delta": "hi"}\n\n', "data: [DONE]\n\n"]


def test_the_fallback_wrapper_passes_the_queue_status_on_at_once(monkeypatch):
    released = None

    async def _stream(url, model, messages, **kwargs):
        yield llm_core._queue_status_event("queued", "Waiting for the local model (1 request ahead)", ahead=1)
        await released.wait()
        yield 'data: {"delta": "hi"}\n\n'
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(llm_core, "stream_llm", _stream)

    async def run():
        nonlocal released
        released = asyncio.Event()
        stream = llm_core.stream_llm_with_fallback([(LOCAL, "m", {})], [{"role": "user", "content": "hi"}])
        first = await asyncio.wait_for(stream.__anext__(), 1)
        released.set()
        return first, [chunk async for chunk in stream]

    first, rest = asyncio.run(run())

    assert _status(first)["stage"] == "queued"
    assert 'data: {"delta": "hi"}\n\n' in rest


def test_the_agent_loop_forwards_the_queue_status(monkeypatch):
    import src.agent_loop as al
    from src.agent_runtime.authority import create_request_authority

    queued = llm_core._queue_status_event("queued", "Waiting for the local model (1 request ahead)", ahead=1)

    async def _stream(url, model, messages, **kwargs):
        yield queued
        yield 'data: {"delta": "No news today."}\n\n'
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(llm_core, "stream_llm", _stream)
    message = "search the web for the latest news"
    authority = create_request_authority(message, owner="alice", session_id="sess-q")

    async def run():
        return [chunk async for chunk in al.stream_agent_loop(
            LOCAL + "/chat/completions", "qwen3:14b",
            [{"role": "user", "content": message}],
            max_rounds=2, relevant_tools={"web_search"},
            owner="alice", session_id="sess-q", request_authority=authority,
        )]

    chunks = asyncio.run(run())
    statuses = [json.loads(chunk[6:]) for chunk in chunks if chunk.startswith("data: {")]
    assert any(
        event.get("type") == "context_status"
        and event.get("data") == json.loads(queued[6:])["data"]
        for event in statuses
    )
