from src.local_model_ops import (
    apply_prefix_pin,
    apply_thinking_budget,
    extract_cache_read_tokens,
    idle_seconds,
    mark_local_endpoint_used,
)


def test_extract_cache_read_from_llama_timings():
    assert extract_cache_read_tokens({}, {"cache_n": 1200}) == 1200
    assert extract_cache_read_tokens({"prompt_tokens_details": {"cached_tokens": 80}}) == 80


def test_thinking_budget_sets_local_fields(monkeypatch):
    monkeypatch.setattr("src.model_context.is_local_endpoint", lambda url: True)
    monkeypatch.setattr("src.ollama_capabilities.is_ollama_url", lambda url: False)
    monkeypatch.setattr("src.local_model_ops.thinking_budget_tokens", lambda settings=None: 2048)
    payload = {"max_tokens": 4096}
    apply_thinking_budget(payload, "http://127.0.0.1:8080/v1", max_tokens=4096, thinking_on=True)
    assert payload["thinking_budget_tokens"] == 2048
    assert payload["reasoning_budget_tokens"] == 2048


def test_answer_room_when_no_explicit_budget(monkeypatch):
    monkeypatch.setattr("src.model_context.is_local_endpoint", lambda url: True)
    monkeypatch.setattr("src.ollama_capabilities.is_ollama_url", lambda url: False)
    monkeypatch.setattr("src.local_model_ops.thinking_budget_tokens", lambda settings=None: 0)
    payload = {"max_tokens": 4096}
    apply_thinking_budget(payload, "http://127.0.0.1:8080/v1", max_tokens=4096, thinking_on=True)
    assert payload["reasoning_budget_tokens"] == 3072


def test_prefix_pin_for_long_document_followup(monkeypatch):
    monkeypatch.setattr("src.model_context.is_local_endpoint", lambda url: True)
    monkeypatch.setattr("src.strata_runtime.fingerprint_strata_url", lambda url: True)
    payload = {}
    messages = [
        {"role": "user", "content": "D" * 3000},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "What is the date?"},
    ]
    apply_prefix_pin(payload, "http://127.0.0.1:8080/v1", messages)
    assert payload["strata_prefix"] == {"messages": 1}
    assert payload["cache_prompt"] is True


def test_idle_tracking_records_use():
    mark_local_endpoint_used("http://127.0.0.1:8080/v1/chat/completions")
    idle = idle_seconds("http://127.0.0.1:8080/v1")
    assert idle is not None and idle < 2
