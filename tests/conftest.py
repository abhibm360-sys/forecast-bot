from __future__ import annotations

import copy
import json
import os
import socket
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fakes import FakeClock, FakeLLM, FakeMetaculus  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
RECORDED = json.loads((FIXTURES / "metaculus_posts.json").read_text())
MANTIC = json.loads((FIXTURES / "mantic_posts.json").read_text())["results"]
MARKETS = json.loads((FIXTURES / "market_payloads.json").read_text())
TYPES = ("binary", "multiple_choice", "numeric", "date", "discrete")


@pytest.fixture(autouse=True)
def _no_real_network(monkeypatch):
    """Tests talk to 127.0.0.1 only: drop proxy settings and any real credentials."""
    for name in list(os.environ):
        if name.upper().endswith("_PROXY") or name in (
            "METACULUS_TOKEN",
            "GEMINI_API_KEY",
            "OPENROUTER_API_KEY",
            "MANTIC_TOKEN",
        ):
            monkeypatch.delenv(name, raising=False)
    real = socket.getaddrinfo

    def local_only(host, *args, **kw):
        if (
            host in (None, "localhost")
            or not any(c.isalpha() for c in str(host).split("%")[0].replace(":", ""))
            or ":" in str(host)
        ):
            return real(host, *args, **kw)
        raise socket.gaierror(f"tests may not look up {host}")

    monkeypatch.setattr(socket, "getaddrinfo", local_only)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)


def recorded_post(kind: str, *, open_for_hours: float | None = 3, fresh: bool = True) -> dict:
    """A real recorded post, optionally re-dated so that it is open now and not yet forecast."""
    post = copy.deepcopy(RECORDED[kind])
    q = post["question"]
    if open_for_hours is not None:
        now = datetime.now(UTC)
        close = (now + timedelta(hours=open_for_hours)).isoformat()
        for obj in (post, q):
            obj["status"] = "open"
            obj["open_time"] = (now - timedelta(minutes=5)).isoformat()
            obj["scheduled_close_time"] = obj["actual_close_time"] = close
            obj["scheduled_resolve_time"] = (now + timedelta(days=20)).isoformat()
    if fresh:
        q["my_forecasts"] = {"history": [], "latest": None, "score_data": {}}
    return post


@pytest.fixture
def post():
    return recorded_post


@pytest.fixture
def question():
    from forecast_bot.questions import parse_post

    def make(kind: str, **kw):
        return parse_post(recorded_post(kind, **kw), "test-cup")[0]

    return make


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def metaculus():
    server = FakeMetaculus([recorded_post(k) for k in TYPES])
    yield server
    server.close()


@pytest.fixture
def llm_server():
    server = FakeLLM()
    yield server
    server.close()
