"""Whole runs over real HTTP against local stand-ins for Metaculus and the model provider."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from conftest import TYPES, recorded_post
from fakes import FakeLLM, FakeMetaculus, gemini_429, gemini_reply

from forecast_bot.config import load_config
from forecast_bot.runner import run
from forecast_bot.state import State

ANSWER_DAY = "2040-01-01"


def scripted(metaculus):
    """A cooperative model: searches once, finishes, then forecasts in the asked format."""

    def answer(model, prompt, body):
        if body.get("tools"):
            return gemini_reply("- searched fact", chunks=[("https://src.example/1", "Source one")])
        last = body["contents"][-1]["parts"][0]["text"]
        if "Forecast now" not in last:
            return json.dumps({"notes": "n", "done": True, "findings": ["fact [S1]"]})
        q = next(q for _, q in metaculus.questions() if q["title"] in prompt)
        kind, scale = q["type"], q.get("scaling") or {}
        if kind == "binary":
            return json.dumps({"rationale": "status quo", "probability": 0.2345})
        if kind == "multiple_choice":
            return json.dumps({"rationale": "r", "probabilities": dict.fromkeys(q["options"], round(1 / len(q["options"]), 4))})
        if kind == "date":
            return json.dumps({"rationale": "r", "percentiles": {"10": "2030-01-01", "50": ANSWER_DAY, "90": "2060-01-01"}})
        lo, hi = scale["range_min"], scale["range_max"]
        return json.dumps({"rationale": "r", "percentiles": {str(x): lo + (hi - lo) * x / 100 for x in (5, 25, 50, 75, 95)}})

    return answer


@pytest.fixture
def world(metaculus, llm_server, clock, tmp_path):
    clock.t = datetime.now(UTC).timestamp()
    llm_server.script = scripted(metaculus)
    cfg = load_config(env={"METACULUS_TOKEN": FakeMetaculus.TOKEN, "GEMINI_API_KEY": FakeLLM.KEY})
    llm_server.models = [m.id for m in cfg.models if m.provider == "gemini"]
    cfg = replace(
        cfg,
        tournaments=tuple(replace(t, slug="test-cup" if i == 0 else t.slug, enabled=i == 0) for i, t in enumerate(cfg.tournaments)),
        test_tournament="test-cup",
        state_dir=tmp_path / "state",
        endpoints={"metaculus": metaculus.url + "/api", "gemini": llm_server.url + "/v1beta", "tools": llm_server.url + "/none"},
    )

    class World:
        def __init__(self):
            self.cfg, self.metaculus, self.llm, self.clock = cfg, metaculus, llm_server, clock

        def go(self, **kw):
            return run(kw.pop("cfg", self.cfg), clock=clock, **kw)

        def model_calls(self):
            return llm_server.count("POST", "generateContent")

    return World()


def test_a_full_run_forecasts_every_type_once(world):
    report = world.go()
    assert report.exit_code == 0 and len(report.submitted) == 5, report.lines
    assert sorted(f["question"] for f in world.metaculus.accepted) == sorted(q["id"] for _, q in world.metaculus.questions())
    assert len(world.metaculus.comments) == 5 and all(c["is_private"] and c["included_forecast"] for c in world.metaculus.comments)
    assert all("src.example" in c["text"] for c in world.metaculus.comments)


def test_the_next_run_finds_nothing_to_do(world):
    world.go()
    posts, calls = world.metaculus.count("POST", "/"), world.model_calls()
    report = world.go()
    assert report.submitted == [] and len(report.already) == 5 and report.exit_code == 0
    assert (world.metaculus.count("POST", "/"), world.model_calls()) == (posts, calls), "no request is spent on done work"


def test_no_duplicates_even_if_the_site_forgets_to_show_the_forecast(world):
    world.go()
    world.metaculus.report_forecasts = False
    assert world.go().submitted == []
    assert len(world.metaculus.accepted) == 5


def test_a_crash_after_sending_does_not_cause_a_second_forecast(world):
    world.go()
    state = State(world.cfg.state_dir / "state.json")
    for entry in state.data["questions"].values():
        entry["status"] = "submitting"
    state.save()
    world.go()
    assert len(world.metaculus.accepted) == 5


def test_dry_run_posts_nothing(world, capsys):
    report = world.go(mode="test", dry_run=True)
    assert len(report.previewed) == 5 and world.metaculus.count("POST", "/") == 0
    out = capsys.readouterr().out
    assert '"probability_yes": 0.2345' in out and "DRY RUN" in out
    assert len(world.go(mode="test", dry_run=True).previewed) == 5, "a dry run leaves no trace in the ledger"


def test_dry_run_on_live_questions_needs_an_explicit_override(world):
    report = world.go(dry_run=True)
    assert report.exit_code == 2 and "preview" in " ".join(report.lines) and world.model_calls() == 0
    assert len(world.go(dry_run=True, allow_live_preview=True).previewed) == 5


def test_a_human_account_token_is_refused(world):
    world.metaculus.user["is_bot"] = False
    report = world.go()
    assert report.exit_code == 2 and "bot account" in " ".join(report.lines)
    assert world.metaculus.accepted == [] and world.model_calls() == 0


def test_a_secondary_bot_is_warned_about(world):
    world.metaculus.user["is_primary_bot"] = False
    assert any("primary" in line for line in world.go().lines)


@pytest.mark.parametrize("missing", ["METACULUS_TOKEN", "GEMINI_API_KEY"])
def test_missing_secrets_are_named(missing, world):
    keys = {k: v for k, v in world.cfg.keys.items() if k != {"METACULUS_TOKEN": "metaculus", "GEMINI_API_KEY": "gemini"}[missing]}
    report = world.go(cfg=replace(world.cfg, keys=keys))
    assert report.exit_code == 2 and missing in " ".join(report.lines)


def test_a_wrong_token_is_a_setup_error(world):
    report = world.go(cfg=replace(world.cfg, keys={**world.cfg.keys, "metaculus": "nope-nope-nope"}))
    assert report.exit_code == 2 and "METACULUS_TOKEN" in " ".join(report.lines)


def test_the_run_limit_defers_the_rest_without_failing(world):
    cfg = replace(world.cfg, limits=replace(world.cfg.limits, requests_per_run=16))
    report = world.go(cfg=cfg)
    assert 1 <= len(report.submitted) < 5 and report.deferred and report.exit_code == 0
    assert world.model_calls() <= 16
    again = world.go()
    assert len(report.submitted) + len(again.submitted) == 5, "deferred questions are picked up next time"


def test_when_every_model_is_out_of_quota_nothing_is_posted(world):
    world.llm.script = lambda *a: gemini_429("day")
    report = world.go()
    assert world.metaculus.accepted == [] and report.exit_code == 0 and report.deferred
    before = world.model_calls()
    world.go()
    assert world.model_calls() == before, "exhausted models are left alone until the reset"


def test_urgent_questions_come_first(world):
    late, soon = recorded_post("binary", open_for_hours=3), recorded_post("binary", open_for_hours=0.6)
    late["question"]["title"], soon["question"]["title"] = "Late question?", "Soon question?"
    late["id"], late["question"]["id"], soon["id"], soon["question"]["id"] = 11, 111, 12, 112
    world.metaculus.tournaments["test-cup"] = [late, soon]
    world.go()
    assert [f["question"] for f in world.metaculus.accepted] == [112, 111]


def test_an_unpublished_tournament_is_a_note_not_a_failure(world):
    later = replace(world.cfg.tournaments[0], slug="spring-futureeval-2027")
    report = world.go(cfg=replace(world.cfg, tournaments=(later, *world.cfg.tournaments)))
    assert len(report.submitted) == 5 and report.exit_code == 0
    assert any("spring-futureeval-2027" in line and "not open" in line for line in report.lines)


def test_a_question_that_keeps_failing_is_dropped_after_three_tries(world):
    world.metaculus.tournaments["test-cup"] = [recorded_post("binary")]
    ok = world.llm.script

    def broken(model, prompt, body):
        return "garbage" if "Forecast now" in body["contents"][-1]["parts"][0]["text"] else ok(model, prompt, body)

    world.llm.script = broken
    for _ in range(3):
        assert world.go().abstained
    before = world.model_calls()
    report = world.go()
    assert world.model_calls() == before and report.abstained == [] and world.metaculus.accepted == []


def test_a_missing_comment_is_added_by_the_next_run(world):
    world.metaculus.tournaments["test-cup"] = [recorded_post("binary")]
    world.metaculus.atomic_endpoint = False
    world.metaculus.fault("/comments/create/", *[(500, {})] * 20)
    world.go()
    assert len(world.metaculus.accepted) == 1 and world.metaculus.comments == []
    world.metaculus.faults.clear()
    world.go()
    assert len(world.metaculus.accepted) == 1 and len(world.metaculus.comments) == 1


def test_public_logs_reveal_neither_forecasts_nor_secrets(world, monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    world.go()
    out = capsys.readouterr()
    text = out.out + out.err
    assert "submitted" in text
    for secret in (FakeMetaculus.TOKEN, FakeLLM.KEY, "0.2345", "23.45", "23.5%", "status quo"):
        assert secret not in text
    saved = "".join(p.read_text() for p in world.cfg.state_dir.rglob("*") if p.is_file())
    assert "0.2345" not in saved and FakeLLM.KEY not in saved and FakeMetaculus.TOKEN not in saved


def test_a_step_summary_is_written_on_github(world, monkeypatch, tmp_path):
    target = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(target))
    world.go()
    text = target.read_text()
    assert re.search(r"submitted\W+5", text, re.I) and "0.2345" not in text


def test_two_runs_at_once_are_prevented(world):
    from forecast_bot.state import RunLock

    with RunLock(world.cfg.state_dir):
        report = world.go()
    assert report.exit_code == 0 and world.model_calls() == 0 and "another run" in " ".join(report.lines)


def test_every_question_type_is_covered():
    assert set(TYPES) == {"binary", "multiple_choice", "numeric", "date", "discrete"}
