from src.model_discovery import ModelDiscovery


class _FakeResponse:
    def __init__(self, payload, ok=True):
        self._payload = payload
        self.is_success = ok

    def json(self):
        return self._payload


def test_strata_health_wins_over_llamacpp_props(monkeypatch):
    discovery = ModelDiscovery(default_host="localhost")

    def fake_get(url, timeout=None):
        if url.endswith("/api/version"):
            return _FakeResponse({}, ok=False)
        if url.endswith("/api/v1/models"):
            return _FakeResponse({"data": []})
        if url.endswith("/health"):
            return _FakeResponse({"status": "ok", "loaded": True, "model": "qwen"})
        if url.endswith("/v1/status"):
            return _FakeResponse({"loaded": True, "auto_load": False})
        if url.endswith("/props"):
            return _FakeResponse({
                "default_generation_settings": {"n_ctx": 4096},
                "total_slots": 1,
                "chat_template": "{{ messages }}",
            })
        return _FakeResponse({}, ok=False)

    monkeypatch.setattr("src.model_discovery.httpx.get", fake_get)
    monkeypatch.setattr("src.strata_runtime.httpx.get", fake_get)
    assert discovery._fingerprint_provider("localhost", 8080) == "strata"
