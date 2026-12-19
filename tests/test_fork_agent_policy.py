"""Fork-specific agent policy regressions preserved across upstream merges."""

import asyncio
import json

import pytest

import src.agent_loop as al
from tests.approval_security_helpers import security_admin  # noqa: F401


def _collect(gen):
    async def _run():
        return [c async for c in gen]

    return asyncio.run(_run())


def _events(chunks):
    out = []
    for chunk in chunks:
        if chunk.startswith("data: ") and not chunk.startswith("data: [DONE]"):
            try:
                out.append(json.loads(chunk[6:]))
            except Exception:
                pass
    return out


def _delta_chunk(text):
    return "data: " + json.dumps({"delta": text}) + "\n\n"


def _patch_loop_basics(monkeypatch):
    from src import llm_core, tool_execution

    monkeypatch.setattr(llm_core, "_get_http_client", lambda: None)
    monkeypatch.setattr("src.tool_capabilities.TOOL_APPROVAL_GATE_ENABLED", False)
    monkeypatch.setattr("src.tool_index.get_tool_index", lambda: None)
    return tool_execution


@pytest.mark.parametrize("message", [
    "List my tasks.",
    'Look up my scheduled task called "Orchid stock audit". Tell me its status and code. Leave it as it is.',
])
def test_scheduled_task_read_keeps_tool_evidence_for_synthesis(monkeypatch, security_admin, message):
    from src import llm_core
    from tests.helpers.authority_fixtures import trusted_execution_authority

    tool_execution = _patch_loop_basics(monkeypatch)
    output = "Found 1 tasks:\n1. Orchid stock audit (fixture-task) — paused; prompt: Check stockroom tulip-2193."
    calls = []

    async def stream(url, model, messages, **kwargs):
        calls.append(list(messages))
        if len(calls) == 1:
            yield "data: " + json.dumps({"type": "tool_calls", "calls": [{
                "id": "tasks-1", "name": "manage_tasks",
                "arguments": json.dumps({"action": "list", "query": "Orchid stock audit"}),
            }]}) + "\n\n"
        else:
            yield _delta_chunk("Orchid stock audit is paused. The stockroom code is tulip-2193.")
        yield "data: [DONE]\n\n"

    async def execute(block, *args, **kwargs):
        assert block.tool_type == "manage_tasks"
        assert json.loads(block.content)["action"] == "list"
        return "manage_tasks", {"output": output, "exit_code": 0}

    monkeypatch.setattr(llm_core, "stream_llm", stream)
    monkeypatch.setattr(tool_execution, "_execute_tool_block_impl", execute)
    authority = trusted_execution_authority(
        message, owner="alice", session_id="fork-policy", policy=None,
        capabilities={"tasks"},
    )
    from dataclasses import replace
    from src.agent_runtime.authority import OperationGrant

    authority = replace(authority, grants=tuple(
        OperationGrant("manage_tasks") if grant.tool == "manage_tasks" else grant
        for grant in authority.grants
    ))
    events = _events(_collect(al.stream_agent_loop(
        "http://local.test/v1", "gemma4:26b", [{"role": "user", "content": message}],
        max_rounds=2, relevant_tools={"manage_tasks"},
        owner="alice", session_id="fork-policy", request_authority=authority,
    )))

    assert len(calls) == 2, events
    assert any("tulip-2193" in json.dumps(msg) for msg in calls[1] if msg.get("role") == "tool")
    assert any("tulip-2193" in (event.get("delta") or event.get("content") or "") for event in events)


@pytest.mark.parametrize("message", [
    'Look up my scheduled task called "Orchid stock audit". Tell me its status.',
    'Pause my recurring task named "Orchid".',
    'Show me the recurring task named "Create inventory report".',
    'Create a summary of the recurring task named "Orchid".',
    'Do not create a recurring task named "Orchid".',
])
def test_recurring_task_creation_fallback_requires_an_explicit_creation_request(message):
    assert al._parse_qwen_explicit_recurring_task_request(message) is None


@pytest.mark.parametrize("message", [
    "Create a recurring task named Orchid daily at 07:30.",
    "Create one disposable scheduled task named Orchid that runs daily at 07:30.",
    "Every morning at 7:30, remind me to audit inventory. Name it Orchid.",
    "Could you schedule a daily task named Orchid at 07:30?",
])
def test_recurring_task_creation_fallback_keeps_explicit_reminders(message):
    tool, command = al._parse_qwen_explicit_recurring_task_request(message)
    args = json.loads(command)
    assert tool == "manage_tasks"
    assert (args["action"], args["name"], args["scheduled_time"]) == ("create", "Orchid", "07:30")
