"""Canonical approval continuation and persisted card behavior."""

import asyncio
import json

import pytest

import src.tool_execution as te
from src.agent_runtime.canonical_adapter import stream_application_turn
from src.tool_approvals import tool_approval_store
from tests.test_canonical_execution_candidate import frames, script
from tests.test_compact_history_provenance import NOTE_ARGS, _drive, _turn

OWNER = 'alice'


@pytest.fixture(autouse=True)
def _safeguards_enabled(monkeypatch):
    """Keep dev's prompt-injection gate assertions under safeguard-on mode."""
    import src.settings as settings_mod
    import src.tool_security as tool_security
    orig_get_setting = settings_mod.get_setting
    monkeypatch.setattr(tool_security, "_full_access_setting_enabled", lambda: False)
    monkeypatch.setattr(
        settings_mod,
        "get_setting",
        lambda key, default=None: True if key == "external_untrusted_context_gate" else orig_get_setting(key, default),
    )


def _pending_ids():
    return set(tool_approval_store._pending)


def _cards(run):
    return [event['data'] for event in run.events if event.get('type') == 'ask_user']


def _gated_run(monkeypatch, **kwargs):
    before = _pending_ids()
    run = asyncio.run(_drive(monkeypatch, _turn(), **kwargs))
    return run, _pending_ids() - before


def _resume(monkeypatch, capability, session_id, executed):
    pending = capability.pending

    async def backend(block, **_kwargs):
        executed.append((block.tool_type, json.loads(block.content)))
        return f'{block.tool_type}: ok', {'output': 'saved', 'exit_code': 0}

    async def go():
        source = [{'role': 'user', 'content': pending.continuation_query}]
        return [chunk async for chunk in stream_application_turn(
            'http://unused.test/v1', 'test-model', source, owner=OWNER,
            session_id=session_id, workspace=pending.workspace or None,
            max_tokens=256, max_rounds=3, max_tool_calls=3, context_length=0,
            request_authority=pending.request_authority, exact_approval=capability,
        )]

    with monkeypatch.context() as patch:
        patch.setattr(te, '_execute_tool_block_impl', backend)
        patch.setattr(te, '_owner_is_admin', lambda owner: True)
        script(patch, [frames(answer='Approved action finished.')])
        return asyncio.run(go())


def test_approval_resumes_the_sealed_call_once_through_the_application(monkeypatch):
    run, created = _gated_run(monkeypatch)
    approval_id, = created
    card, = _cards(run)
    assert card['approval_id'] == approval_id
    assert run.backend_calls == []

    for owner, chat in [('mallory', run.session_id), (OWNER, 'another-chat')]:
        assert tool_approval_store.consume(
            approval_id, owner=owner, session_id=chat, decision='approve_task') is None
    capability = tool_approval_store.consume(
        approval_id, owner=OWNER, session_id=run.session_id, decision='approve_task')
    assert capability is not None

    executed = []
    _resume(monkeypatch, capability, run.session_id, executed)
    _resume(monkeypatch, capability, run.session_id, executed)
    assert executed == [('manage_notes', NOTE_ARGS)]
    assert tool_approval_store.consume(
        approval_id, owner=OWNER, session_id=run.session_id, decision='approve_task') is None


def test_a_sealing_failure_preserves_the_refusal(monkeypatch):
    def refuse(**_kwargs):
        raise ValueError('cannot seal this operation')

    monkeypatch.setattr(tool_approval_store, 'create', refuse)
    run, created = _gated_run(monkeypatch)

    assert run.backend_calls == [] and _cards(run) == [] and created == set()
    refused, = run.blocked
    assert refused['blocked'] is True


@pytest.mark.parametrize(('decision', 'resolution'), [
    ('approve', 'approve_task'),
    ('deny', 'deny'),
])
def test_exact_card_resolution_persists_without_a_standing_grant(
    monkeypatch, tmp_path, decision, resolution,
):
    from core.models import ChatMessage
    from routes import chat_routes
    from tests.helpers.database import isolated_session_database

    run, created = _gated_run(monkeypatch)
    approval_id, = created
    card, = _cards(run)
    pending = tool_approval_store.peek(approval_id)
    assert pending.exact_only
    assert [event.get('ask_user') for event in run.recorded_events] == [card]

    with isolated_session_database(tmp_path) as (sessions, db):
        monkeypatch.setattr(chat_routes, 'SessionLocal', db.SessionLocal)
        sessions.create_session(
            session_id=run.session_id, name='test', endpoint_url='x', model='m',
            rag=False, owner=OWNER,
        )
        sessions.add_message(run.session_id, ChatMessage(
            'assistant', card['question'], metadata={'tool_events': run.recorded_events},
        ))
        session = sessions.get_session(run.session_id)
        assert chat_routes._mark_tool_approval_resolved(
            session, approval_id, decision, exact_only=pending.exact_only,
        )
        reloaded = sessions.get_session(run.session_id)
        stored_card = reloaded.history[-1].metadata['tool_events'][0]['ask_user']
        assert stored_card['approval_id'] == approval_id
        assert stored_card['resolved'] == resolution
        assert '_server_grant' not in stored_card


def _batch_round(*calls):
    return {'choices': [{'delta': {'tool_calls': [
        {'index': index, 'id': call_id, 'type': 'function',
         'function': {'name': name, 'arguments': json.dumps(args)}}
        for index, (call_id, name, args) in enumerate(calls)
    ]}}]}


def _resume_events(monkeypatch, capability, session_id, *, prompt, backend, context_length=0,
                   bypass_gate=False):
    from src.agent_runtime.journal import mark_dispatch, record_dispatch_result
    from src.tool_capabilities import tool_result_is_successful

    pending = capability.pending
    captured = {}

    async def run_backend(block, **kwargs):
        mark_dispatch()
        description, result = backend(block)
        record_dispatch_result(succeeded=tool_result_is_successful(result))
        return description, result

    async def go():
        source = [{'role': 'user', 'content': prompt}]
        return [chunk async for chunk in stream_application_turn(
            'http://unused.test/v1', 'test-model', source, owner=OWNER,
            session_id=session_id, workspace=pending.workspace or None,
            max_tokens=256, max_rounds=3, max_tool_calls=6,
            context_length=context_length,
            request_authority=pending.request_authority, exact_approval=capability,
        )]

    with monkeypatch.context() as patch:
        patch.setattr(te, '_execute_tool_block_impl', run_backend)
        patch.setattr(te, '_owner_is_admin', lambda owner: True)
        if bypass_gate:
            patch.setattr('src.tool_capabilities.TOOL_APPROVAL_GATE_ENABLED', False)
        requests = script(patch, [frames(answer='Approved action finished.')])
        chunks = asyncio.run(go())
        captured['requests'] = requests
    events = [json.loads(chunk[6:]) for chunk in chunks
              if chunk.startswith('data: ') and chunk != 'data: [DONE]\n\n']
    return chunks, events, captured


def test_deferred_note_body_validation_tracks_remaining_companions(monkeypatch):
    prompt = 'Create a note Side with content Lisbon and add checklist items milk to Shop.'
    checklist = {'action': 'add', 'title': 'Shop', 'checklist_items': [{'text': 'milk'}]}
    body = {'action': 'add', 'title': 'Side', 'content': 'Lisbon'}
    other = {'action': 'add', 'title': 'Errands', 'checklist_items': [{'text': 'bread'}]}

    for deferred in ((body, other), (other, body)):
        before = _pending_ids()
        run = asyncio.run(_drive(
            monkeypatch, _turn(), user_text=prompt,
            rounds=[_batch_round(
                ('first', 'manage_notes', checklist),
                ('body', 'manage_notes', deferred[0]),
                ('second', 'manage_notes', deferred[1]),
            )],
        ))
        approval_id, = _pending_ids() - before
        assert _cards(run)
        capability = tool_approval_store.consume(
            approval_id, owner=OWNER, session_id=run.session_id, decision='approve_task')
        assert capability is not None

        executed = []

        def backend(block):
            args = json.loads(block.content)
            executed.append((args.get('title'), args.get('content'), args.get('checklist_items')))
            return f'{block.tool_type}: ok', {'output': 'saved', 'exit_code': 0}

        _chunks, events, _captured = _resume_events(
            monkeypatch, capability, run.session_id, prompt=prompt, backend=backend,
            bypass_gate=True,
        )
        outputs = [event for event in events if event.get('type') == 'tool_output']
        assert all(event.get('operation_succeeded') for event in outputs), outputs
        assert {item[0] for item in executed} == {'Shop', 'Side', 'Errands'}
        assert 'requested note body' not in json.dumps(outputs)

    before = _pending_ids()
    run = asyncio.run(_drive(
        monkeypatch, _turn(), user_text=prompt,
        rounds=[_batch_round(
            ('first', 'manage_notes', checklist),
            ('body', 'manage_notes', body),
            ('second', 'manage_notes', other),
        )],
    ))
    approval_id, = _pending_ids() - before
    capability = tool_approval_store.consume(
        approval_id, owner=OWNER, session_id=run.session_id, decision='approve_task')
    assert capability is not None
    executed = []

    def failing_backend(block):
        args = json.loads(block.content)
        executed.append(args.get('title'))
        if args.get('title') == 'Side':
            return 'manage_notes: failed', {'error': 'synthetic note failure', 'output': 'failed', 'exit_code': 1}
        return f'{block.tool_type}: ok', {'output': 'saved', 'exit_code': 0}

    _chunks, events, _captured = _resume_events(
        monkeypatch, capability, run.session_id, prompt=prompt, backend=failing_backend,
        bypass_gate=True,
    )
    outputs = [event for event in events if event.get('type') == 'tool_output']
    assert executed == ['Shop', 'Side'], executed
    refused = [event for event in outputs if isinstance(event.get('error'), str)
               and 'requested note body' in event['error']]
    assert len(refused) == 1, outputs
    assert refused[0].get('execution_attempted') is False


def test_approval_resume_trim_subtracts_schema_tokens(monkeypatch):
    import src.context_compactor as context_compactor
    from src.context_budget import estimate_tool_tokens

    run, created = _gated_run(monkeypatch)
    approval_id, = created
    capability = tool_approval_store.consume(
        approval_id, owner=OWNER, session_id=run.session_id, decision='approve_task')
    assert capability is not None
    captured = []
    original_trim = context_compactor.trim_for_context

    def recording_trim(messages, context_length, reserve_tokens=512):
        captured.append((context_length, reserve_tokens))
        return original_trim(messages, context_length, reserve_tokens=reserve_tokens)

    with monkeypatch.context() as patch:
        patch.setattr(context_compactor, 'trim_for_context', recording_trim)
        _chunks, _events, data = _resume_events(
            patch, capability, run.session_id,
            prompt=capability.pending.continuation_query or 'Add a note that says hello.',
            backend=lambda block: (f'{block.tool_type}: ok', {'output': 'saved', 'exit_code': 0}),
            context_length=32768,
        )
    requests = data['requests']
    assert requests
    tools = requests[0][0].get('tools') or []
    schema_tokens = estimate_tool_tokens(tools)
    assert schema_tokens > 0
    approval_trims = [
        item for item in captured
        if item[0] == 32768 - schema_tokens
    ]
    assert approval_trims, captured
    context_length, reserve_tokens = approval_trims[0]
    assert context_length == 32768 - schema_tokens
    assert context_length + schema_tokens <= 32768
    assert reserve_tokens <= max(1, context_length // 2) + 512
