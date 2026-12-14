"""Offline tests of the Gemini client: request format and response parsing (no network)."""

import json

import pytest

from agents import prompts as P
from llm import GeminiClient, make_client
from llm.clients import _retry_delay


@pytest.fixture
def client():
    return GeminiClient("gemini-test", api_key="test-key")


def test_request_uses_json_schema_and_system_instruction(client):
    body = client.request_body("SYS", "USER", P.STEP_SCHEMA, 8000)
    gen = body["generationConfig"]
    assert gen["responseMimeType"] == "application/json"
    assert gen["responseJsonSchema"] == P.STEP_SCHEMA
    assert gen["maxOutputTokens"] == 8000
    assert gen["thinkingConfig"] == {"thinkingLevel": "low"}
    assert body["systemInstruction"]["parts"][0]["text"] == "SYS"
    assert body["contents"][0]["parts"][0]["text"] == "USER"
    json.dumps(body)  # serialisable


def test_parse_skips_thought_parts_and_counts_thinking_tokens(client):
    resp = {
        "candidates": [{"content": {"parts": [
            {"text": "thinking...", "thought": True},
            {"text": '{"thought": "go", "action": "go_to", "args": ["fridge"]}'}]},
            "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 1200, "candidatesTokenCount": 30, "thoughtsTokenCount": 70},
        "modelVersion": "gemini-test-001",
    }
    r = client.parse_response(resp, 0.5)
    assert r.data == {"thought": "go", "action": "go_to", "args": ["fridge"]}
    assert (r.tokens_in, r.tokens_out, r.served_by, r.error) == (1200, 100, "gemini-test-001", None)


def test_blocked_and_truncated_replies_are_errors(client):
    r = client.parse_response({"promptFeedback": {"blockReason": "SAFETY"}}, 0.1)
    assert r.data is None and r.error == "blocked: SAFETY"
    r = client.parse_response({"candidates": [{"content": {"parts": [{"text": '{"thought": "unfini'}]},
                                               "finishReason": "MAX_TOKENS"}]}, 0.1)
    assert r.data is None and r.error == "finish_reason: MAX_TOKENS"


def test_retry_delay_follows_server_hint():
    assert _retry_delay('{"retryDelay": "17s"}', 0) == 18.0
    assert _retry_delay("", 0) == 2.0 and _retry_delay("", 10) == 120.0


def test_make_client_routes_gemini_models(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert isinstance(make_client("gemini-4-hydrogen"), GeminiClient)


def test_hosted_gemma_is_decoded_like_local_models(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    c = make_client("gemma-4-31b-it")
    gen = c.request_body("S", "U", P.STEP_SCHEMA, 8000)["generationConfig"]
    assert gen["temperature"] == 0 and gen["seed"] == 0
    assert "thinkingConfig" not in gen and gen["responseJsonSchema"] == P.STEP_SCHEMA


class _Resp:
    def __init__(self, body): self.body = body
    def read(self): return json.dumps(self.body).encode()
    def __enter__(self): return self
    def __exit__(self, *a): return False


def _http_error(code, body="{}"):
    import io
    import urllib.error
    return urllib.error.HTTPError("u", code, "err", {}, io.BytesIO(body.encode()))


def test_overload_is_waited_out_then_succeeds(monkeypatch, client):
    import time
    import urllib.request
    calls = []
    ok = {"candidates": [{"content": {"parts": [{"text": '{"a": 1}'}]}, "finishReason": "STOP"}]}

    def fake(req, timeout):
        calls.append(1)
        if len(calls) < 3:
            raise _http_error(503)
        return _Resp(ok)
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    assert client._post({}) == ok and len(calls) == 3


def test_long_overload_stops_the_run(monkeypatch, client):
    import time
    import urllib.request
    from llm import QuotaExhausted, ServiceUnavailable

    monkeypatch.setattr(time, "sleep", lambda s: None)
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout: (_ for _ in ()).throw(_http_error(503)))
    with pytest.raises(ServiceUnavailable):
        client._post({})
    daily = '{"error": {"details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}}'
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout: (_ for _ in ()).throw(_http_error(429, daily)))
    with pytest.raises(QuotaExhausted):
        client._post({})
