"""
Tests for app/llm_client.py: rate-limit retry and reasoning-leak stripping.

Every provider call is mocked at requests.post; nothing reaches the network.
"""

import pytest
import requests

from app import config, llm_client
from app.llm_client import LLMConnectionError, LLMRateLimitError, call_llm_until


class FakeResponse:
    """Minimal stand-in for requests.Response."""

    def __init__(self, status_code: int, payload: dict | None = None, headers: dict | None = None):
        self.status_code = status_code
        self._payload = payload or {}
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code} Client Error")

    def json(self):
        return self._payload


OK_PAYLOAD_BY_PROVIDER = {
    "groq": {"choices": [{"message": {"content": "SELECT 1;"}}]},
    "openrouter": {"choices": [{"message": {"content": "SELECT 1;"}}]},
    "anthropic": {"content": [{"text": "SELECT 1;"}]},
}


@pytest.fixture
def fake_post(monkeypatch):
    """Queue of responses returned by successive requests.post calls."""
    queue = []
    calls = []

    def _post(*args, **kwargs):
        calls.append(kwargs)
        return queue.pop(0)

    monkeypatch.setattr(llm_client.requests, "post", _post)
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)
    return queue, calls


@pytest.mark.parametrize("provider", ["groq", "openrouter", "anthropic"])
def test_429_raises_rate_limit_error(monkeypatch, fake_post, provider):
    monkeypatch.setattr(config, "LLM_PROVIDER", provider)
    queue, _ = fake_post
    queue.append(FakeResponse(429))
    with pytest.raises(LLMRateLimitError):
        llm_client.call_llm("sys", "user")


@pytest.mark.parametrize("provider", ["groq", "openrouter", "anthropic"])
def test_call_llm_until_retries_after_rate_limit(monkeypatch, fake_post, provider):
    monkeypatch.setattr(config, "LLM_PROVIDER", provider)
    queue, calls = fake_post
    queue.extend([FakeResponse(429), FakeResponse(200, OK_PAYLOAD_BY_PROVIDER[provider])])

    result = call_llm_until("sys", "user", is_valid=lambda s: s.startswith("SELECT"))

    assert result == "SELECT 1;"
    assert len(calls) == 2


def test_persistent_rate_limit_is_raised_after_max_attempts(monkeypatch, fake_post):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    queue, calls = fake_post
    queue.extend([FakeResponse(429)] * 3)

    with pytest.raises(LLMRateLimitError):
        call_llm_until("sys", "user", is_valid=lambda s: True, max_attempts=3)
    assert len(calls) == 3


def test_rate_limit_error_is_still_a_connection_error():
    # Callers (Streamlit UI, CLI harness) only catch LLMConnectionError.
    assert issubclass(LLMRateLimitError, LLMConnectionError)


def test_bad_key_is_not_retried(monkeypatch, fake_post):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    queue, calls = fake_post
    queue.append(FakeResponse(401))

    with pytest.raises(LLMConnectionError) as exc_info:
        call_llm_until("sys", "user", is_valid=lambda s: True)
    assert not isinstance(exc_info.value, LLMRateLimitError)
    assert len(calls) == 1


def test_strip_removes_leaked_planning_preamble():
    text = "I need to:\n1. Find the station\n2. Compute the average\nBruxelles-Central averages 3.2 minutes."
    assert llm_client._strip_reasoning_leak(text) == "Bruxelles-Central averages 3.2 minutes."


def test_strip_removes_think_tags():
    text = "<think>scratch work</think>SELECT 1;"
    assert llm_client._strip_reasoning_leak(text) == "SELECT 1;"


def test_strip_keeps_numbered_list_in_weekly_report():
    report = (
        "# RailPulse Weekly Operations Brief\n2026-08-01 to 2026-08-07\n\n"
        "## Recommendations\n1. Review Jurbise.\n2. Monitor Charleroi-Central."
    )
    assert llm_client._strip_reasoning_leak(report) == report


def test_strip_keeps_numbered_list_in_consultant_answer():
    answer = "The three most delayed stations are:\n1. Gouvy\n2. Jurbise\n3. Charleroi-Central"
    assert llm_client._strip_reasoning_leak(answer) == answer


def test_the_wait_is_the_one_the_provider_asks_for(monkeypatch, fake_post):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(config, "GROQ_API_KEYS", ["k1", "k2"])
    slept = []
    monkeypatch.setattr(llm_client.time, "sleep", slept.append)
    queue, _ = fake_post
    queue.extend([
        FakeResponse(429, headers={"retry-after": "20"}),
        FakeResponse(429, headers={"retry-after": "12.5"}),
        FakeResponse(200, OK_PAYLOAD_BY_PROVIDER["groq"]),
    ])
    assert call_llm_until("sys", "user", is_valid=lambda s: True) == "SELECT 1;"
    assert slept == [12.5]


def test_a_spent_daily_quota_is_raised_without_waiting(monkeypatch, fake_post):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: pytest.fail("should not wait"))
    queue, calls = fake_post
    queue.append(FakeResponse(429, headers={"retry-after": "1800"}))
    with pytest.raises(LLMRateLimitError):
        call_llm_until("sys", "user", is_valid=lambda s: True)
    assert len(calls) == 1


def test_the_waits_of_one_call_add_up_to_the_maximum_at_most(monkeypatch, fake_post):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(config, "GROQ_API_KEYS", ["k1"])
    slept = []
    monkeypatch.setattr(llm_client.time, "sleep", slept.append)
    queue, _ = fake_post
    queue.extend([FakeResponse(429, headers={"retry-after": "20"})] * 2)
    with pytest.raises(LLMRateLimitError):
        call_llm_until("sys", "user", is_valid=lambda s: True)
    assert slept == [20]


@pytest.mark.parametrize("groq_wait, expected", [("20", 20), ("1800", 5)])
def test_auto_waits_for_the_provider_that_gave_a_usable_delay(monkeypatch, groq_wait, expected):
    # OpenRouter gives no delay: its assumed 5 s must not replace Groq's 20 s,
    # but it is the one to wait for when Groq's daily quota is spent.
    monkeypatch.setattr(config, "LLM_PROVIDER", "auto")
    monkeypatch.setattr(config, "AUTO_PROVIDER_ORDER", ("groq", "openrouter"))
    monkeypatch.setattr(config, "GROQ_API_KEYS", ["k1"])

    def _post(url, **kwargs):
        return FakeResponse(429, headers={"retry-after": groq_wait} if "groq" in url else {})

    monkeypatch.setattr(llm_client.requests, "post", _post)
    with pytest.raises(LLMRateLimitError) as e:
        llm_client.call_llm("sys", "user")
    assert e.value.retry_after == expected


def test_a_long_rate_limit_says_how_long(monkeypatch, fake_post):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(config, "GROQ_API_KEYS", ["k1"])
    queue, _ = fake_post
    queue.append(FakeResponse(429, headers={"retry-after": "1800"}))
    with pytest.raises(LLMRateLimitError, match="in about 30 min"):
        llm_client.call_llm("sys", "user")


@pytest.mark.parametrize("failure", [
    FakeResponse(429, headers={"retry-after": "1800"}),
    FakeResponse(500),
])
def test_an_answer_already_written_survives_a_failed_retry(monkeypatch, fake_post, failure):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(config, "GROQ_API_KEYS", ["k1"])
    queue, _ = fake_post
    queue.extend([FakeResponse(200, OK_PAYLOAD_BY_PROVIDER["groq"]), failure])
    answer = call_llm_until("sys", "user", is_valid=lambda s: False)
    assert answer == "SELECT 1;"
    assert answer.answered_by.startswith("groq")


@pytest.mark.parametrize("last", [
    FakeResponse(500),
    FakeResponse(200, {"choices": [{"message": {"content": "<think>hm</think>"}}]}),
])
def test_an_empty_retry_does_not_replace_an_earlier_answer(monkeypatch, fake_post, last):
    # An answer that is only leaked reasoning is empty once stripped.
    monkeypatch.setattr(config, "GROQ_API_KEYS", ["k1"])
    empty = {"choices": [{"message": {"content": "<think>hm</think>"}}]}
    queue, _ = fake_post
    queue.extend([FakeResponse(200, OK_PAYLOAD_BY_PROVIDER["groq"]), FakeResponse(200, empty), last])
    assert call_llm_until("sys", "user", is_valid=lambda s: False) == "SELECT 1;"


@pytest.mark.parametrize("second", [
    FakeResponse(429, headers={"retry-after": "1800"}),
    FakeResponse(403),
])
def test_the_groq_error_talks_about_the_key_that_frees_first(monkeypatch, fake_post, second):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(config, "GROQ_API_KEYS", ["k1", "k2"])
    monkeypatch.setattr(llm_client, "_groq_key_index", 0)
    queue, _ = fake_post
    queue.extend([FakeResponse(429, headers={"retry-after": "10"}), second])
    with pytest.raises(LLMRateLimitError, match="in about 10 s") as e:
        llm_client.call_llm("sys", "user")
    assert e.value.retry_after == 10


@pytest.mark.parametrize("line", [
    "Policy: I cannot provide this information due to safety guidelines.",
    "Safety: I\u2019m unable to help with that request, please ask something else.",
    "Moderation: je ne peux pas r\u00e9pondre \u00e0 cette question pour des raisons de s\u00e9curit\u00e9.",
    "Policy: I will not provide an answer to this kind of question.",
    "Safety: Sorry, I can not help with this kind of request.",
    "**Moderation:** I'm sorry, but I cannot assist with this kind of request.",
])
def test_a_long_moderation_refusal_is_not_an_answer(line):
    assert llm_client.is_meta_line(line)


@pytest.mark.parametrize("provider", ["groq", "anthropic"])
@pytest.mark.parametrize("status, logged", [(401, False), (403, True), (500, True)])
def test_an_error_body_is_logged_except_for_a_rejected_key(monkeypatch, fake_post, caplog, provider, status, logged):
    # A 401 body can quote part of the key.
    monkeypatch.setattr(config, "LLM_PROVIDER", provider)
    monkeypatch.setattr(config, "GROQ_API_KEYS", ["k1"])
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "k1")
    queue, _ = fake_post
    queue.append(FakeResponse(status, {"error": {"message": "Refused: detail_abcd"}}))
    with caplog.at_level("INFO"), pytest.raises(LLMConnectionError):
        llm_client.call_llm("sys", "user")
    assert ("detail_abcd" in caplog.text) is logged
