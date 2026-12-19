"""Saved web modes, evidence history and chat-route permissions."""

import pytest

from core.models import ChatMessage
from src.assistant_preferences import AssistantPreferences
from src.search_evidence import previous_search_evidence


@pytest.mark.parametrize("message", ["Did you search the web?", "Which sources did you use?", "Show me the sources", "¿Has buscado en internet?"])
def test_search_record_questions_reuse_saved_evidence(message):
    sources = [{"url": "https://news.example/article", "read_status": "failed", "snippet_available": True}]
    history = [ChatMessage("assistant", "News summary", metadata={
        "web_sources": sources, "search_reports": [{"state": "ok", "pages_read": 0, "results": 1}],
    })]
    evidence = previous_search_evidence(message, history)
    assert evidence["searched"] is True
    assert evidence["pages_read"] == 0
    assert evidence["sources"] == sources


def test_new_lookup_request_is_not_treated_as_a_question_about_previous_searches():
    assert previous_search_evidence("Did you search the web for current laptop prices? Search again.", []) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "override", "enabled"), [
    ("off", True, False), ("always", None, True), ("always", False, False),
])
async def test_nonstream_chat_applies_saved_mode(monkeypatch, mode, override, enabled):
    from routes import chat_routes
    from src import llm_core
    from src.request_models import ChatRequest
    from tests.test_foreground_model_routing import _RouteRequest, _chat_endpoint

    endpoint, _ = _chat_endpoint(monkeypatch)
    monkeypatch.setattr(chat_routes, "load_preferences", lambda sid: AssistantPreferences(search_mode=mode))
    build_context = chat_routes.build_chat_context
    observed = []

    async def capture(*args, **kwargs):
        observed.append(kwargs["use_web"])
        return await build_context(*args, **kwargs)

    async def answer(*args, **kwargs):
        return "answer"

    monkeypatch.setattr(chat_routes, "build_chat_context", capture)
    monkeypatch.setattr(llm_core, "llm_call_async", answer)
    result = await endpoint(
        _RouteRequest("chat"), ChatRequest(message="Question", session="session-1", use_web=override),
    )
    assert result["response"] == "answer"
    assert observed == [enabled]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["chat", "agent"])
@pytest.mark.parametrize("saved_mode", ["off", None], ids=["off", "default-always"])
async def test_saved_mode_controls_prefetch_and_request_authority(monkeypatch, mode, saved_mode):
    from routes import chat_routes
    from src.agent_runtime.authority import ExactOperation
    from src.tool_policy import WEB_ACCESS_TOOL_NAMES
    from tests.test_foreground_model_routing import _RouteRequest, _chat_stream_endpoint

    captured = {}
    endpoint = _chat_stream_endpoint(monkeypatch, mode, captured, capture_context=True)
    options = AssistantPreferences(search_mode=saved_mode) if saved_mode else AssistantPreferences()
    monkeypatch.setattr(chat_routes, "load_preferences", lambda sid: options)
    message = ("Open https://example.com in the browser and search the web for its latest news"
               if saved_mode == "off" else "What is 2 + 2?")
    monkeypatch.setattr(chat_routes, "coerce_message_and_session", lambda *args, **kwargs: (message, "session-1"))

    async def agent(*args, **kwargs):
        captured["disabled"] = kwargs["disabled_tools"]
        captured["authority"] = kwargs["request_authority"]
        yield 'data: {"delta":"done"}\n\n'
        yield "data: [DONE]\n\n"

    monkeypatch.setattr("src.agent_runtime.canonical_adapter.stream_application_turn", agent)
    request = _RouteRequest(mode)
    request._form["message"] = message
    if saved_mode == "off":
        # Even contradictory legacy API flags cannot bypass saved Off.
        request._form.update({"use_web": "true", "allow_web_search": "true"})
    else:
        request._form.pop("allow_web_search", None)
    response = await endpoint(request)
    events = "".join([part async for part in response.body_iterator])
    enabled = options.search_mode == "always"
    assert captured["build_context"]["use_web"] is enabled
    assert '"mode": "' + options.search_mode + '"' in events
    assert '"stage": "search_decision"' not in events
    authority = captured["authority"]
    assert authority.permits(ExactOperation.normalize("web_search", '{"query":"news"}')) is enabled
    if not enabled:
        assert WEB_ACCESS_TOOL_NAMES <= captured["disabled"]
        for tool, arguments in [("web_fetch", '{"url":"https://example.com"}'),
                                ("private_browser", '{"action":"open","url":"https://example.com"}')]:
            assert not authority.permits(ExactOperation.normalize(tool, arguments))
