"""Tests for llm.py. No network: the Gemini client is replaced by a fake."""

import json

import pytest
from google.genai import errors, types

from logistics_ai import llm


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    """For every test: log to a temp file, skip the throttle, record sleeps instead of sleeping."""
    monkeypatch.setattr(llm, "LOG_PATH", tmp_path / "logs" / "calls.jsonl")
    monkeypatch.setattr(llm, "_wait_for_rate_limit", lambda: None)
    sleeps = []
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    monkeypatch.setattr(llm.random, "uniform", lambda a, b: 0.5)  # fixed jitter
    return sleeps


# --- cost_usd -----------------------------------------------------------------


def test_cost_input_only():
    assert llm.cost_usd(llm.FLASH_LITE, 1_000_000, 0, 0) == pytest.approx(0.30)


def test_cost_output_only():
    assert llm.cost_usd(llm.FLASH, 0, 1_000_000, 0) == pytest.approx(3.75)


def test_cost_thinking_billed_as_output():
    only_thinking = llm.cost_usd(llm.FLASH_LITE, 0, 0, 1_000_000)
    only_output = llm.cost_usd(llm.FLASH_LITE, 0, 1_000_000, 0)
    assert only_thinking == pytest.approx(only_output) == pytest.approx(2.50)


def test_cost_mixed_call():
    # 1,200 in, 300 out, 500 thinking on Flash: (1200*0.75 + 800*3.75) / 1M
    assert llm.cost_usd(llm.FLASH, 1_200, 300, 500) == pytest.approx(0.0039)


def test_cost_unknown_model_raises():
    with pytest.raises(KeyError):
        llm.cost_usd("gemini-made-up", 10, 10, 0)


# --- log_call -----------------------------------------------------------------


def make_result(**overrides):
    fields = dict(
        text="hello",
        model=llm.FLASH_LITE,
        input_tokens=10,
        output_tokens=5,
        thinking_tokens=0,
        latency_ms=123.4,
        cost_usd=0.0000155,
        finish_reason="STOP",
    )
    fields.update(overrides)
    return llm.CallResult(**fields)


def test_log_call_writes_one_json_line_per_call(tmp_path):
    log_path = tmp_path / "nested" / "calls.jsonl"  # directory does not exist yet
    llm.log_call(make_result(), {"temperature": 0.0}, log_path)
    llm.log_call(make_result(finish_reason="MAX_TOKENS"), {"temperature": 1.0}, log_path)

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert set(first) == {
        "ts", "model", "settings", "input_tokens", "output_tokens",
        "thinking_tokens", "latency_ms", "cost_usd", "finish_reason",
    }
    assert first["model"] == llm.FLASH_LITE
    assert first["settings"] == {"temperature": 0.0}
    assert first["ts"].endswith("+00:00")  # UTC ISO timestamp
    assert "text" not in first  # the log holds measurements, not content
    assert json.loads(lines[1])["finish_reason"] == "MAX_TOKENS"


# --- call_model with a fake client -----------------------------------------------


def fake_response(text="ok", thoughts=None):
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=[types.Part(text=text)]),
                finish_reason=types.FinishReason.STOP,
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=12, candidates_token_count=3, thoughts_token_count=thoughts
        ),
    )


class FakeClient:
    """Mimics client.models.generate_content: raises each queued error, then returns."""

    def __init__(self, errors_to_raise, response):
        self.models = self  # so client.models.generate_content(...) works
        self.errors_to_raise = list(errors_to_raise)
        self.response = response
        self.calls = 0

    def generate_content(self, model, contents, config):
        self.calls += 1
        if self.errors_to_raise:
            raise self.errors_to_raise.pop(0)
        return self.response


def rate_limit_error(retry_delay=None):
    body = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota"}}
    if retry_delay:
        body["error"]["details"] = [
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay}
        ]
    return errors.ClientError(429, body)


def test_call_model_returns_result_and_logs():
    client = FakeClient([], fake_response(thoughts=None))
    result = llm.call_model("hi", llm.FLASH_LITE, temperature=0.0, client=client)

    assert result.text == "ok"
    assert (result.input_tokens, result.output_tokens, result.thinking_tokens) == (12, 3, 0)
    assert result.finish_reason == "STOP"
    assert result.cost_usd == pytest.approx(llm.cost_usd(llm.FLASH_LITE, 12, 3, 0))
    logged = json.loads(llm.LOG_PATH.read_text(encoding="utf-8"))
    assert logged["settings"]["temperature"] == 0.0


def test_429_then_success_honours_server_delay(isolate):
    client = FakeClient([rate_limit_error(retry_delay="7s")], fake_response())
    result = llm.call_model("hi", client=client)

    assert result.text == "ok"
    assert client.calls == 2
    assert isolate == [7.5]  # server's 7s + 0.5s jitter


def test_5xx_retries_with_exponential_backoff(isolate):
    server_error = errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE"}})
    client = FakeClient([server_error, server_error], fake_response())
    llm.call_model("hi", client=client)

    assert client.calls == 3
    assert isolate == [2.5, 4.5]  # 2s, 4s, each + 0.5s jitter


def test_400_is_not_retried(isolate):
    bad_request = errors.ClientError(400, {"error": {"code": 400, "status": "INVALID_ARGUMENT"}})
    client = FakeClient([bad_request], fake_response())

    with pytest.raises(errors.ClientError):
        llm.call_model("hi", client=client)
    assert client.calls == 1
    assert isolate == []


def test_gives_up_after_max_attempts():
    client = FakeClient([rate_limit_error()] * llm.MAX_ATTEMPTS, fake_response())

    with pytest.raises(errors.ClientError):
        llm.call_model("hi", client=client)
    assert client.calls == llm.MAX_ATTEMPTS
    assert not llm.LOG_PATH.exists()  # a failed call logs nothing
