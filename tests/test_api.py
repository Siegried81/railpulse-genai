"""
Offline tests for the FastAPI layer (api/main.py).

The mapping tests stub `answer_question` so each HTTP outcome is checked in
isolation. The integration test drives the real pipeline with requests.post
mocked and a tiny throwaway SQLite DB, so it proves the API-to-engine wiring,
the read-only guardrailed query, and the ungrounded check all still hold on the
HTTP path. Nothing reaches the network and the real DB is never touched.
"""

import sqlite3
import time
from types import SimpleNamespace

import pytest
import requests
from fastapi import HTTPException
from fastapi.testclient import TestClient

from api import main as api
from app import config, llm_client
from app.llm_client import LLMConnectionError


@pytest.fixture
def client():
    return TestClient(api.app)


# --- Liveness and config -----------------------------------------------------


def test_health(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200 and resp.json() == {"status": "ok"}


def test_config_reports_provider_and_no_secret(client, monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(config, "GROQ_API_KEYS", ["sk-secret-groq"])
    resp = client.get("/api/config")
    assert resp.status_code == 200
    body = resp.json()
    assert "sk-secret" not in resp.text
    assert body["llm_provider"] == "groq"
    assert body["llm_model"] == config.GROQ_MODEL


# --- /ask outcome mapping (answer_question stubbed) --------------------------


def _result(**over):
    base = {
        "answer": "Gouvy saw delays up to 10 minutes.",
        "sql": 'SELECT "Stations Name" FROM liveboard_records;',
        "rows": [{"Stations Name": "Gouvy"}],
        "sql_by": "groq · openai/gpt-oss-120b",
        "answer_by": "groq · openai/gpt-oss-120b",
        "ungrounded": [],
    }
    base.update(over)
    return base


def test_ask_answer_path(client, monkeypatch):
    monkeypatch.setattr(api, "answer_question", lambda q: _result())
    resp = client.post("/ask", json={"question": "Delays at Gouvy?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["no_query"] is False
    assert body["answer"].startswith("Gouvy saw delays")
    assert body["sql"].startswith("SELECT")
    assert body["rows"] == [{"Stations Name": "Gouvy"}]
    assert body["sql_by"] == "groq · openai/gpt-oss-120b"
    assert body["ungrounded"] == []


def test_ask_no_query_is_200_not_error(client, monkeypatch):
    monkeypatch.setattr(
        api, "answer_question",
        lambda q: _result(
            answer="I can't answer that with the data I have access to. Platform data is unavailable.",
            sql=None, rows=None, answer_by=None,
        ),
    )
    resp = client.post("/ask", json={"question": "Worst platform at Gouvy?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["no_query"] is True
    assert body["sql"] is None and body["rows"] is None
    assert "Platform data is unavailable" in body["answer"]


def test_ask_llm_unreachable_is_503(client, monkeypatch):
    def _raise(q):
        raise LLMConnectionError("backend down")

    monkeypatch.setattr(api, "answer_question", _raise)
    resp = client.post("/ask", json={"question": "Delays at Gouvy?"})
    assert resp.status_code == 503
    assert "backend down" in resp.json()["detail"]


def test_ask_guardrail_block_is_422(client, monkeypatch):
    def _raise(q):
        raise ValueError("Query blocked by guardrails: unknown column")

    monkeypatch.setattr(api, "answer_question", _raise)
    resp = client.post("/ask", json={"question": "Weather at Gouvy?"})
    assert resp.status_code == 422
    assert "guardrails" in resp.json()["detail"]


@pytest.mark.parametrize("question", ["", "x" * 501])
def test_ask_rejects_bad_length(client, question):
    """Empty and over-500-character questions fail Pydantic validation (422)."""
    resp = client.post("/ask", json={"question": question})
    assert resp.status_code == 422


# --- Integration: real engine, requests.post + DB mocked ---------------------


class FakeResponse:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code} Client Error")

    def json(self):
        return self._payload


def test_ask_end_to_end_through_real_engine(client, monkeypatch, tmp_path):
    """POST /ask drives the whole pipeline: a generated SELECT is run read-only
    against a tiny DB and the consultant answer comes back, all over HTTP."""
    path = tmp_path / "tiny.db"
    conn = sqlite3.connect(path)
    conn.execute('CREATE TABLE liveboard_records ("Stations Name" TEXT, delay_seconds INTEGER)')
    conn.executemany("INSERT INTO liveboard_records VALUES (?, ?)", [("Gouvy", 600), ("Gouvy", 90)])
    conn.commit()
    conn.close()
    monkeypatch.setattr(config, "DB_PATH", str(path))

    queue = [
        FakeResponse(200, {"choices": [{"message": {
            "content": 'SELECT "Stations Name", delay_seconds FROM liveboard_records;'}}]}),
        FakeResponse(200, {"choices": [{"message": {
            "content": "Gouvy saw delays up to 10 minutes; worth a look."}}]}),
    ]
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: queue.pop(0))

    resp = client.post("/ask", json={"question": "Delays at Gouvy?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["no_query"] is False
    assert body["rows"] == [
        {"Stations Name": "Gouvy", "delay_seconds": 600},
        {"Stations Name": "Gouvy", "delay_seconds": 90},
    ]
    assert body["ungrounded"] == []
    assert body["answer_by"] == "groq · openai/gpt-oss-120b"


# --- API protection: off by default, on via env (for a public deploy) --------


@pytest.fixture
def _reset_rate_limit():
    """Clear the in-memory rate-limit store around a test that turns it on."""
    api._rate_hits.clear()
    yield
    api._rate_hits.clear()


def test_health_stays_open_even_with_a_key_set(client, monkeypatch):
    monkeypatch.setattr(config, "API_KEY", "secret")
    assert client.get("/api/health").status_code == 200


def test_ask_is_open_when_no_key_is_configured(client, monkeypatch):
    # The default: no key set -> the endpoint answers without a header (local dev).
    monkeypatch.setattr(config, "API_KEY", "")
    monkeypatch.setattr(api, "answer_question", lambda q: _result())
    assert client.post("/ask", json={"question": "Delays at Gouvy?"}).status_code == 200


def test_ask_401_without_or_with_wrong_key_when_configured(client, monkeypatch):
    monkeypatch.setattr(config, "API_KEY", "secret")
    monkeypatch.setattr(api, "answer_question", lambda q: _result())
    assert client.post("/ask", json={"question": "Delays at Gouvy?"}).status_code == 401
    assert client.post(
        "/ask", json={"question": "Delays at Gouvy?"}, headers={"X-API-Key": "wrong"}
    ).status_code == 401


def test_non_ascii_key_is_401_not_500(monkeypatch):
    """hmac.compare_digest raises TypeError on a non-ASCII str, and Starlette
    decodes header values as latin-1, so a raw `X-API-Key: é` used to crash the
    dependency (500). TestClient can't send a non-ASCII header value, so the
    dependency is called directly."""
    monkeypatch.setattr(config, "API_KEY", "secret")
    with pytest.raises(HTTPException) as exc:
        api.require_api_key(x_api_key="é")
    assert exc.value.status_code == 401


def test_ask_200_with_the_correct_key(client, monkeypatch):
    monkeypatch.setattr(config, "API_KEY", "secret")
    monkeypatch.setattr(api, "answer_question", lambda q: _result())
    resp = client.post(
        "/ask", json={"question": "Delays at Gouvy?"}, headers={"X-API-Key": "secret"}
    )
    assert resp.status_code == 200
    assert resp.json()["answer"].startswith("Gouvy saw delays")


def test_rate_limit_returns_429_past_the_cap(client, monkeypatch, _reset_rate_limit):
    monkeypatch.setattr(config, "API_KEY", "")  # no key gate, so this isolates the limiter
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 3)
    monkeypatch.setattr(api, "answer_question", lambda q: _result())
    for _ in range(3):
        assert client.post("/ask", json={"question": "Delays at Gouvy?"}).status_code == 200
    assert client.post("/ask", json={"question": "Delays at Gouvy?"}).status_code == 429


def test_rate_limit_store_is_swept_of_idle_clients(monkeypatch, _reset_rate_limit):
    """50 IPs call once each, the window passes, one more call lands on the
    1,000th-call sweep, and the store keeps at most that one caller. The
    dependency is called with a stub request so each call can carry its own IP
    (TestClient reports every request as the same host)."""
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 3)
    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    # 949 earlier calls, so the 51st call below is the 1,000th and triggers the sweep.
    monkeypatch.setattr(api, "_rate_calls", 949)

    def _request(ip):
        return SimpleNamespace(client=SimpleNamespace(host=ip), headers={})

    for i in range(50):
        api.rate_limit(_request(f"10.0.0.{i}"))
    assert len(api._rate_hits) == 50

    clock[0] += api._RATE_WINDOW_SECONDS + 1
    api.rate_limit(_request("10.0.1.1"))
    assert len(api._rate_hits) <= 1


def _render_start_command_params() -> dict:
    """Parse the API start command from docs/deep-dive.md with uvicorn's own CLI.

    The real command lives in the Render dashboard, not in the repo, so this
    guards the documented command only: a dashboard edit goes unseen.
    """
    import re
    import shlex
    from pathlib import Path

    from uvicorn.main import main as uvicorn_cli

    doc = (Path(__file__).resolve().parent.parent / "docs" / "deep-dive.md").read_text(encoding="utf-8")
    match = re.search(r"`python -m uvicorn (api\.main:app[^`]*)`", doc)
    assert match, "docs/deep-dive.md must give the API start command"
    args = shlex.split(match.group(1).replace("$PORT", "10000"))
    return uvicorn_cli.make_context("uvicorn", args).params


def test_render_start_command_ignores_forwarded_for():
    # On Render public requests reach uvicorn from a local proxy at 127.0.0.1,
    # which uvicorn trusts by default: a request sent with
    # "X-Forwarded-For: 1.2.3.4" was logged as 1.2.3.4, so a client chose its
    # own rate-limit key. With proxy headers off, uvicorn never reads the header.
    assert _render_start_command_params()["proxy_headers"] is False


def test_forwarded_for_cannot_pick_its_own_rate_limit_key(monkeypatch, _reset_rate_limit):
    """Uvicorn's proxy middleware copies X-Forwarded-For into request.client
    when it trusts the peer (by default 127.0.0.1, where Render's proxy sits).
    Wrapped here with trust for every peer, a client that changes the header on
    each call must still hit the cap: the limit can't depend on a start flag."""
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    monkeypatch.setattr(config, "API_KEY", "")
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 3)
    monkeypatch.setattr(api, "answer_question", lambda q: _result())
    proxied = TestClient(ProxyHeadersMiddleware(api.app, trusted_hosts="*"))
    codes = [
        proxied.post(
            "/ask", json={"question": "Delays at Gouvy?"},
            headers={"X-Forwarded-For": f"1.2.3.{i}"},
        ).status_code
        for i in range(4)
    ]
    assert codes == [200, 200, 200, 429]


def test_health_does_not_wait_for_the_ask_thread_pool():
    import inspect

    assert inspect.iscoroutinefunction(api.health)
