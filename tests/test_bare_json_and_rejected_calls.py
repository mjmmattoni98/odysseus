"""Bare JSON tool calls, rejected native-call repair and the fenced salvage
prompt swap."""
import asyncio
import json

import pytest

import src.agent_loop as al
from src.agent_tools import parse_tool_blocks, strip_tool_blocks
from src.tool_schemas import function_call_rejection_reason


# ---------------------------------------------------------------------------
# Bare {"name", "arguments"|"parameters"} JSON
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    '{"name": "manage_notes", "arguments": {"action": "add", "title": "milk"}}',
    'I will add it.\n```json\n{"name": "manage_notes", "parameters": {"action": "add", "title": "milk"}}\n```',
])
def test_bare_json_call_executes_for_registered_tools_in_text_mode(text):
    blocks = parse_tool_blocks(text)
    assert [b.tool_type for b in blocks] == ["manage_notes"]
    assert json.loads(blocks[0].content) == {"action": "add", "title": "milk"}
    assert "manage_notes" not in strip_tool_blocks(text)


@pytest.mark.parametrize("text", [
    '{"name": "Alice", "arguments": {"age": 3}}',                 # not a tool
    '{"name": "run", "arguments": {"command": "ls"}}',            # alias, not a registered name
    '{"name": "bash", "arguments": "ls -la"}',                    # args not an object
    '{"name": "bash", "arguments": {"command": "ls"}, "id": 1}',  # extra keys
    '{"steps": [{"name": "bash", "arguments": {"command": "ls"}}]}',  # nested data
    'Here is the JSON you asked for: {"name": "Widget", "price": 3}',
])
def test_ordinary_json_is_never_executed(text):
    assert parse_tool_blocks(text) == []


def test_native_routes_accept_bare_json_only_as_the_whole_response():
    call = '{"name": "web_search", "arguments": {"query": "python 3.14 release"}}'
    assert [b.tool_type for b in parse_tool_blocks(call, skip_fenced=True)] == ["web_search"]
    assert [b.tool_type for b in parse_tool_blocks("```json\n" + call + "\n```", skip_fenced=True)] == ["web_search"]
    example = "To search you would send " + call + " to the API."
    assert parse_tool_blocks(example, skip_fenced=True) == []
    assert strip_tool_blocks(example, skip_fenced=True) == example


# ---------------------------------------------------------------------------
# Rejected native calls / empty rounds / cut-off calls on the canonical loop
# ---------------------------------------------------------------------------

def test_rejection_reasons_explain_the_problem():
    assert "no tool named" in function_call_rejection_reason("frobnicate", "{}")
    assert "not valid JSON" in function_call_rejection_reason("bash", "{not json")
    assert "'query'" in function_call_rejection_reason("web_search", "{}")
    assert function_call_rejection_reason("bash", '{"command": "ls"}') is None


def _collect(gen):
    async def _run():
        return [c async for c in gen]
    return asyncio.run(_run())


def _run_loop(monkeypatch, rounds, *, max_rounds=4):
    from src import llm_core, tool_execution
    from src.agent_runtime.authority import create_request_authority
    from src.tool_policy import ToolPolicy

    calls = []
    executed = []

    async def _fake_exec(block, *a, **k):
        executed.append(block.tool_type)
        return (block.tool_type, {"output": "ok", "exit_code": 0})

    monkeypatch.setattr(tool_execution, "_execute_tool_block_impl", _fake_exec)
    # Keep the test offline: no embeddings/index/database work.
    monkeypatch.setattr("src.tool_index.get_tool_index", lambda: None)

    async def _fake_stream(url, model, messages, **kwargs):
        calls.append({
            "messages": [dict(m) for m in messages],
            "tools": kwargs.get("tools"),
            "system": [m.get("content") for m in messages if m.get("role") == "system"],
            "last": dict(messages[-1]),
        })
        step = rounds[min(len(calls) - 1, len(rounds) - 1)]
        if step.get("tool_calls"):
            event = {"type": "tool_calls", "calls": step["tool_calls"]}
            if step.get("truncated"):
                event["truncated"] = True
            yield f"data: {json.dumps(event)}\n\n"
        if step.get("text") is not None:
            yield f'data: {json.dumps({"delta": step["text"]})}\n\n'
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(llm_core, "stream_llm", _fake_stream)
    message = "search the web for the latest news"
    policy = ToolPolicy()
    authority = create_request_authority(
        message, owner="alice", session_id="bare-json", policy=policy,
        capabilities={"search_browser"}, execution_allowed=True,
    )
    events = _types(_collect(al.stream_agent_loop(
        "http://x/v1", "qwen3:14b",
        [{"role": "user", "content": message}],
        max_rounds=max_rounds, relevant_tools={"web_search"},
        owner="alice", session_id="bare-json",
        request_authority=authority, tool_policy=policy,
    )))
    return events, calls, executed


def _types(chunks):
    out = []
    for c in chunks:
        if c.startswith("data: ") and not c.startswith("data: [DONE]"):
            try:
                out.append(json.loads(c[6:]))
            except Exception:
                pass
        elif c.startswith("event: error"):
            out.append({"type": "event_error", "raw": c})
    return out


@pytest.mark.parametrize("max_rounds", [4, None])
def test_rejected_native_call_is_fed_back_once(monkeypatch, max_rounds):
    bad = {"id": "c1", "name": "frobnicate", "arguments": "{}"}
    events, calls, executed = _run_loop(
        monkeypatch, [{"tool_calls": [bad]}, {"tool_calls": [bad]}, {"text": "sorry"}],
        max_rounds=max_rounds,
    )

    assert executed == [], "an unoffered native call is never executed"
    assert len(calls) >= 2
    tool_msgs = [m for m in calls[1]["messages"] if m.get("role") == "tool"]
    assert tool_msgs and tool_msgs[-1]["tool_call_id"] == "c1"
    content = json.dumps(tool_msgs[-1])
    assert "NOT EXECUTED" in content and "no tool named" in content
    assert "web_search" in content
    if len(calls) > 2:
        # One-shot: the second rejection is not fed back again.
        assert len([m for m in calls[2]["messages"] if m.get("role") == "tool"]) == len(tool_msgs)


def test_empty_native_round_swaps_in_the_fenced_prompt(monkeypatch):
    _, calls, executed = _run_loop(monkeypatch, [{"text": ""}, {"text": "Done."}], max_rounds=3)
    first_system = "\n".join(c or "" for c in calls[0]["system"])
    retry_system = "\n".join(c or "" for c in calls[1]["system"])
    assert "Use the native tool schemas for this turn" in first_system
    assert "Use the native tool schemas for this turn" not in retry_system
    assert "Tool availability is turn-local" in retry_system
    assert "```web_search" in calls[1]["last"]["content"]
    assert not calls[1]["tools"]
    assert executed == []


def test_a_tool_call_cut_off_at_the_output_limit_is_not_run(monkeypatch):
    # The arguments still parse; only the provider's flag says they are cut off.
    cut = {"id": "c1", "name": "web_search", "arguments": '{"query": "latest news"}'}
    events, calls, executed = _run_loop(monkeypatch, [
        {"tool_calls": [cut], "truncated": True},
        {"text": "Here is what I found."},
    ], max_rounds=4)

    assert executed == []
    assert len(calls) == 1
    assert any(event.get("type") == "event_error" for event in events)
    assert any("truncated" in str(event).lower() for event in events)


def test_a_cut_off_call_ends_the_turn_without_retry(monkeypatch):
    cut = {"id": "c1", "name": "web_search", "arguments": '{"query": "latest news"}'}
    events, calls, executed = _run_loop(monkeypatch, [
        {"tool_calls": [cut], "truncated": True},
        {"tool_calls": [dict(cut, id="c2")], "truncated": True},
        {"text": "unreachable"},
    ], max_rounds=4)

    assert executed == []
    assert len(calls) == 1
    assert any(event.get("type") == "event_error" for event in events)


def test_textual_tool_calls_in_a_cut_off_reply_do_not_run_either(monkeypatch):
    cut = {"id": "c1", "name": "web_search", "arguments": '{"query": "latest news"}'}
    _, calls, executed = _run_loop(monkeypatch, [
        {
            "tool_calls": [cut],
            "truncated": True,
            "text": '<tool_call><invoke name="web_search"><parameter name="query">'
                    'other news</parameter></invoke></tool_call>',
        },
        {"text": "Here is what I found."},
    ], max_rounds=4)

    assert executed == []
    assert len(calls) == 1


def test_a_turn_ended_by_cut_off_calls_runs_no_retry_afterwards(monkeypatch):
    search = {"id": "s1", "name": "web_search", "arguments": '{"query": "latest news"}'}
    cut = {"id": "c1", "name": "web_search", "arguments": '{"query": "latest news again"}'}
    garbled = "That search got garbled. Let me retry."
    events, calls, executed = _run_loop(monkeypatch, [
        {"tool_calls": [search]},
        {"tool_calls": [cut], "truncated": True, "text": garbled},
        {"tool_calls": [dict(cut, id="c2")], "truncated": True, "text": garbled},
        {"text": "unreachable"},
    ], max_rounds=6)

    assert executed == ["web_search"]
    assert len(calls) == 2
    assert any(event.get("type") == "event_error" for event in events)
