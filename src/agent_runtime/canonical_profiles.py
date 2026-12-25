"""Prompt, context and budget projections, never authority or outcome owners."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from types import SimpleNamespace


_DATETIME_CONTEXT_PREFIXES = (
    "[Context — current date/time",
    "Current UTC date and time:",
)


def _is_injected_datetime_context(message) -> bool:
    """Whether this is a date/time context injected by a prior turn.

    The clock block is request-local, not user-authored history. Drop old
    copies (both the main and compact formats) before inserting the current
    one so long chats crossing midnight never keep using a stale timestamp.
    """
    if not isinstance(message, dict) or message.get('role') != 'user':
        return False
    content = str(message.get('content') or '')
    if not content.startswith(_DATETIME_CONTEXT_PREFIXES):
        return False
    return (message.get('_agent_injected') in (True, 'context', 'task_timezone')
            or 'refreshed each turn; not part of your instructions' in content)


@dataclass(frozen=True)
class ExecutionProfile:
    name: str
    compact: bool = False

    def limits(self, max_rounds, max_tool_calls, *, native=False, browser=False):
        if self.compact:
            from .runtime_selection import (
                interactive_execution_limit, interactive_tool_call_limit,
                native_execution_limits,
            )
            if native:
                return native_execution_limits(max_rounds)
            return (interactive_execution_limit(max_rounds),
                    interactive_tool_call_limit(max_tool_calls, browser_offered=browser))
        tool_limit = int(max_tool_calls or 0)
        return (None if max_rounds is None else max(1, int(max_rounds)),
                tool_limit if tool_limit > 0 else None)

    def fixed_prompt(self, options, schemas):
        from backend.agent.compact_prompt import build_system_prompt, native_input_files_clause
        from backend.agent.compact_tool_surface import EXPLICIT_EXECUTE_TOOLS, compact_schemas
        from backend.agent.prompt_tools import ACTIVE_PLAN_DIRECTIVE, PLAN_MODE_DIRECTIVE, configured_prompt
        from .runtime_selection import native_workspace_runtime
        from src.model_profiles import is_odysseus_merged_tools_model
        from src.prompt_security import UNTRUSTED_CONTEXT_POLICY

        textual = bool(options.get('force_textual_tool_transport'))
        if self.compact:
            dynamic = {s['function']['name']: s for s in options.get('external_tool_schemas') or ()}
            schemas = [dynamic.get(s['function']['name'], s)
                       for s in compact_schemas(schemas, model=options['model'])]
            prompt = build_system_prompt(
                current_utc=None,
                execute_code_enabled=any(s['function']['name'] in EXPLICIT_EXECUTE_TOOLS
                                         for s in schemas),
                native_workspace_enabled=native_workspace_runtime(
                    options.get('client_runtime_context'), options.get('workspace')),
                external_runtime_tools=frozenset(dynamic),
                client_runtime_context=options.get('client_runtime_context'),
                whole_draft_target=False, native_input_files_clause=native_input_files_clause)
        else:
            prompt = configured_prompt(
                {schema['function']['name'] for schema in schemas},
                set(options.get('disabled_tools') or ()),
                compact=True, textual=textual,
            )
        prompt = UNTRUSTED_CONTEXT_POLICY + '\n\n' + prompt
        policy = options.get('tool_policy')
        if getattr(policy, 'mode', None) == 'guide_only':
            from src.tool_policy import GUIDE_ONLY_DIRECTIVE

            prompt += '\n\n' + GUIDE_ONLY_DIRECTIVE
        else:
            if options.get('plan_mode'):
                prompt += '\n\n' + PLAN_MODE_DIRECTIVE
            elif (options.get('approved_plan') or '').strip():
                prompt += '\n\n' + ACTIVE_PLAN_DIRECTIVE.rstrip()
            if textual and schemas:
                prompt += ('\nTo call a tool, emit <tool_call>{"name":"offered_name",'
                           '"arguments":{}}</tool_call> with a JSON object for arguments.')
                names = [schema['function']['name'] for schema in schemas]
                example = 'web_search' if 'web_search' in names else names[0]
                example_args = ('{"query": "your search"}' if example == 'web_search'
                                else '{}')
                prompt += (
                    '\nFenced tool calls are also accepted with the tool name as the '
                    f'language tag, for example:\n```{example}\n{example_args}\n```'
                )
        temperature = options.get('temperature', 0.3)
        if self.compact and is_odysseus_merged_tools_model(options['model']):
            temperature = 0.0
        return ({'role': 'system', 'content': prompt}, schemas, temperature)

    def prepare(self, options, schemas, raw_history, *, owner):
        from backend.agent.compact_history import conversation
        from .canonical_history import nondestructive_context_projection

        prefix, schemas, temperature = self.fixed_prompt(options, schemas)
        from src.context_budget import estimate_tool_tokens

        schema_tokens = estimate_tool_tokens(schemas) if schemas else 0
        resolution = options.get('context_resolution')
        context_budget = (resolution.budget_limit if resolution is not None
                          and resolution.applies_to(options['endpoint_url'], options['model'])
                          else options.get('context_length', 0))
        if options.get('defer_context_shaping'):
            context_budget = None
        # HTTP context already includes the safety policy. Keep it once in the
        # canonical prefix, including for direct and held-native entrypoints.
        from src.prompt_security import UNTRUSTED_CONTEXT_POLICY

        cleaned_history = []
        task_clock_text = None
        for message in raw_history:
            if (message.get('role') == 'system'
                    and message.get('content') == UNTRUSTED_CONTEXT_POLICY):
                continue
            if _is_injected_datetime_context(message):
                if (message.get('_agent_injected') == 'task_timezone'
                        and isinstance(message.get('content'), str)):
                    task_clock_text = message['content']
                continue
            cleaned_history.append(message)
        raw_history = cleaned_history
        if self.compact:
            adapted_history = _adapt_raw_history_for_compact(raw_history)
            # Feed the compact projector the same authorized snapshot. Keep
            # the live user item separate so its multimodal blocks stay intact.
            if adapted_history[-1].get('role') == 'user':
                prior, current = adapted_history[:-1], adapted_history[-1:]
            else:
                prior, current = adapted_history, []
            memory_sources = {
                'saved memory: pinned context', 'saved memory: retrieved context',
            }
            memories = [m for m in options['messages'] if m.get('role') == 'user'
                        and (m.get('metadata') or {}).get('source') in memory_sources
                        and (m.get('metadata') or {}).get('trusted') is False]
            history = conversation(SimpleNamespace(history=[m for m in prior if m not in memories]),
                                           [*memories, *current], owner=owner)
            if history and history[-1].get('role') == 'user':
                clock_text = task_clock_text or (
                    f'Current UTC date and time: {datetime.now(timezone.utc).isoformat()}. '
                    '(refreshed each turn; not part of your instructions)'
                )
                clock_note = {
                    'role': 'user',
                    '_agent_injected': 'context',
                    'content': clock_text,
                }
                history = [*history[:-1], clock_note, history[-1]]
            if context_budget:
                history = nondestructive_context_projection(
                    history, context_budget=context_budget,
                    max_tokens=options.get('max_tokens', 768),
                    schema_tokens=schema_tokens,
                )
        else:
            from .route_request import is_direct_conversation_message

            last_user_idx = next(
                (index for index in range(len(raw_history) - 1, -1, -1)
                 if isinstance(raw_history[index], dict)
                 and raw_history[index].get('role') == 'user'
                 and is_direct_conversation_message(raw_history[index])),
                None,
            )
            if last_user_idx is not None:
                clock_text = task_clock_text
                if not clock_text:
                    try:
                        from src.user_time import current_datetime_context_message

                        clock_text = str(
                            current_datetime_context_message().get('content') or ''
                        )
                    except Exception:
                        clock_text = ''
                if clock_text:
                    clock_note = {
                        'role': 'user',
                        '_agent_injected': 'context',
                        'content': clock_text,
                    }
                    raw_history = [
                        *raw_history[:last_user_idx],
                        clock_note,
                        *raw_history[last_user_idx:],
                    ]
            history = nondestructive_context_projection(
                raw_history, context_budget=context_budget,
                max_tokens=options.get('max_tokens', 4096),
                schema_tokens=schema_tokens,
            )
        if context_budget:
            from src.context_budget import tool_output_char_cap

            cap = tool_output_char_cap(context_budget)
            if cap:
                capped = []
                for message in history:
                    content = message.get('content') if isinstance(message, dict) else None
                    meta = message.get('metadata') if isinstance(message, dict) else None
                    if (isinstance(meta, dict)
                            and meta.get('source') in {'web search results', 'prefetched search context'}
                            and isinstance(content, str) and len(content) > cap):
                        message = dict(message)
                        message['content'] = (
                            content[:cap].rstrip()
                            + '\n... [search context truncated to fit the model context]'
                        )
                    capped.append(message)
                history = capped
        return [prefix, *history], schemas, temperature


def _adapt_raw_history_for_compact(raw_messages):
    """Adapt raw conversation messages into compact stored turn shape."""
    adapted = []
    i = 0
    n = len(raw_messages)
    while i < n:
        msg = raw_messages[i]
        role = msg.get('role')
        if role == 'user':
            adapted.append(dict(msg))
            i += 1
        elif role == 'assistant':
            trace = [dict(msg)]
            j = i + 1
            while j < n and raw_messages[j].get('role') in {'tool', 'assistant'}:
                trace.append(dict(raw_messages[j]))
                j += 1
            has_tools = any(m.get('role') == 'tool' or m.get('tool_calls') for m in trace)
            if has_tools and not (msg.get('metadata') or {}).get('clean_v3_turn'):
                final_assistant = next((m for m in reversed(trace) if m.get('role') == 'assistant' and m.get('content')), trace[-1])
                final_msg = dict(final_assistant)
                meta = dict(final_msg.get('metadata') or {})
                meta['clean_v3_turn'] = trace
                final_msg['metadata'] = meta
                adapted.append(final_msg)
            else:
                adapted.extend(trace)
            i = j
        else:
            adapted.append(dict(msg))
            i += 1
    return adapted


MAIN_PROFILE = ExecutionProfile('main')
WRAPPED_COMPACT_PROFILE = ExecutionProfile('main-wrapped-compact', compact=True)
