"""Whole runs over real HTTP against local stand-ins for Metaculus and the model provider."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from conftest import TYPES, recorded_post
from fakes import FakeLLM, FakeMetaculus, gemini_429, gemini_reply

from forecast_bot.budget import Model
from forecast_bot.config import load_config
from forecast_bot.runner import run
from forecast_bot.state import State

ANSWER_DAY = "2040-01-01"


def scripted(metaculus):
    """A cooperative model: searches once, finishes, then forecasts in the asked format."""

    def answer(model, prompt, body):
        if {"google_search": {}} in body.get("tools", []):
            return gemini_reply("- searched fact", chunks=[("https://src.example/1", "Source one")])
        last = body["contents"][-1]["parts"][0]["text"]
        if "Forecast now" not in last:
            return json.dumps({"notes": "n", "done": True, "findings": ["fact [S1]"]})
        q = next(q for _, q in metaculus.questions() if q["title"] in prompt)
        kind, scale = q["type"], q.get("scaling") or {}
        if kind == "binary":
            return json.dumps({"rationale": "status quo", "probability": 0.234})
        if kind == "multiple_choice":
            return json.dumps(
                {
                    "rationale": "r",
                    "probabilities": dict.fromkeys(q["options"], round(1 / len(q["options"]), 4)),
                }
            )
        if kind == "date":
            return json.dumps(
                {"rationale": "r", "percentiles": {"10": "2030-01-01", "50": ANSWER_DAY, "90": "2060-01-01"}}
            )
        lo, hi = scale["range_min"], scale["range_max"]
        return json.dumps(
            {"rationale": "r", "percentiles": {str(x): lo + (hi - lo) * x / 100 for x in (5, 25, 50, 75, 95)}}
        )

    return answer


@pytest.fixture
def world(metaculus, llm_server, clock, tmp_path):
    clock.t = datetime.now(UTC).timestamp()
    llm_server.script = scripted(metaculus)
    cfg = load_config(env={"METACULUS_TOKEN": FakeMetaculus.TOKEN, "GEMINI_API_KEY": FakeLLM.KEY})
    # the shipped config has no search model (Google Search grounding is not free for new projects); the fake
    # service grounds happily, so the tests keep one
    cfg = replace(cfg, models=cfg.models + (Model("gemini-test-search", "gemini", ("search",), rpm=10, daily=500),))
    llm_server.models = [m.id for m in cfg.models if m.provider == "gemini"]
    cfg = replace(
        cfg,
        tournaments=tuple(
            replace(t, slug="test-cup" if i == 0 else t.slug, project_id=None, enabled=i == 0)
            for i, t in enumerate(cfg.tournaments)
        ),
        test_tournament="test-cup",
        state_dir=tmp_path / "state",
        endpoints={
            "metaculus": metaculus.url + "/api",
            "gemini": llm_server.url + "/v1beta",
            "tools": llm_server.url + "/none",
        },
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
    assert sorted(f["question"] for f in world.metaculus.accepted) == sorted(
        q["id"] for _, q in world.metaculus.questions()
    )
    assert len(world.metaculus.comments) == 5 and all(
        c["is_private"] and c["included_forecast"] for c in world.metaculus.comments
    )
    assert all("src.example" in c["text"] for c in world.metaculus.comments)
    tools = [t for r in world.llm.requests for t in (r["body"] or {}).get("tools", [])]
    assert {"code_execution": {}} in tools, "distributions are calculated in Python by some members"


def test_the_next_run_finds_nothing_to_do(world):
    world.go()
    posts, calls = world.metaculus.count("POST", "/"), world.model_calls()
    report = world.go()
    assert report.submitted == [] and len(report.already) == 5 and report.exit_code == 0
    assert (world.metaculus.count("POST", "/"), world.model_calls()) == (posts, calls), (
        "no request is spent on done work"
    )


def test_no_duplicates_even_if_the_site_forgets_to_show_the_forecast(world):
    world.go()
    world.metaculus.report_forecasts = False
    assert world.go().submitted == []
    assert len(world.metaculus.accepted) == 5


def test_losing_the_saved_memory_costs_neither_duplicates_nor_quota(world):
    """GitHub may evict the cache at any time; the site's own record is then enough."""
    import shutil

    world.go()
    calls = world.model_calls()
    shutil.rmtree(world.cfg.state_dir)
    report = world.go()
    assert len(report.already) == 5 and world.model_calls() == calls
    assert len(world.metaculus.accepted) == 5 and len(world.metaculus.comments) == 5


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
    assert '"probability_yes": 0.234' in out and "DRY RUN" in out
    assert len(world.go(mode="test", dry_run=True).previewed) == 5, "a dry run leaves no trace in the ledger"


def test_a_test_run_takes_one_question_of_each_type(world):
    """The practice area can hold many questions, and a test must not eat the day's quota."""
    for i in range(4):
        extra = recorded_post("binary")
        extra["id"], extra["question"]["id"] = 9000 + i, 9100 + i
        world.metaculus.tournaments["test-cup"].append(extra)
    assert len(world.go(mode="test").submitted) == 5
    kinds = [world.metaculus.find(f["question"])[1]["type"] for f in world.metaculus.accepted]
    assert sorted(kinds) == sorted(TYPES)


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
    keys = {
        k: v
        for k, v in world.cfg.keys.items()
        if k != {"METACULUS_TOKEN": "metaculus", "GEMINI_API_KEY": "gemini"}[missing]
    }
    report = world.go(cfg=replace(world.cfg, keys=keys))
    assert report.exit_code == 2 and missing in " ".join(report.lines)


@pytest.mark.parametrize("status", [401, 403])
def test_a_wrong_token_is_a_setup_error(world, status):
    world.metaculus.refusal = status
    report = world.go(cfg=replace(world.cfg, keys={**world.cfg.keys, "metaculus": "nope-nope-nope"}))
    assert report.exit_code == 2 and "METACULUS_TOKEN" in " ".join(report.lines)


def test_the_bot_works_without_the_account_endpoint(world):
    """The documentation of the gateway does not promise `/users/me/`; the listing proves the token."""
    world.metaculus.fault("/users/me/", *[(403, {"detail": "not available"})] * 20)
    report = world.go()
    assert len(report.submitted) == 5 and report.exit_code == 0
    assert any("account type" in line for line in report.lines)


def test_a_contest_that_is_closed_to_this_account_does_not_stop_the_others(world):
    """A refusal means a bad token only while nothing has shown that the token is good."""
    other = replace(world.cfg.tournaments[0], slug="invitation-only")
    cfg = replace(world.cfg, tournaments=(other, *world.cfg.tournaments))
    world.metaculus.fault("/posts/", (403, {"detail": "You do not have permission."}))
    report = world.go(cfg=cfg)
    assert len(report.submitted) == 5 and report.exit_code == 0
    assert any("invitation-only: not open" in line for line in report.lines)


def test_a_refused_model_key_is_a_setup_error(world):
    world.llm.fault("/models", (400, {"error": {"message": "API key not valid"}}))
    report = world.go()
    assert (
        report.exit_code == 2
        and "GEMINI_API_KEY" in " ".join(report.lines)
        and world.metaculus.accepted == []
    )


def test_a_bug_on_one_question_does_not_stop_the_others(world, monkeypatch):
    import forecast_bot.forecaster as module

    real = module.build_comment

    def buggy(q, *args):
        if q.type == "numeric":
            raise ZeroDivisionError
        return real(q, *args)

    monkeypatch.setattr(module, "build_comment", buggy)
    report = world.go()
    assert len(report.submitted) == 4 and len(report.failed) == 1 and report.exit_code == 0


def test_the_site_being_down_is_not_a_crash(world):
    world.metaculus.fault("/users/me/", *[(503, {})] * 20)
    report = world.go()
    assert report.exit_code == 1 and "next run" in " ".join(report.lines)


def test_the_check_command_reports_each_connection(world, capsys):
    from forecast_bot.__main__ import check

    assert check(world.cfg, world.clock) == 0
    out = capsys.readouterr().out
    assert out.count("OK ") == 3 and "the token works" in out
    assert world.metaculus.count("POST", "/") == 0
    world.metaculus.user["is_bot"] = False
    assert check(world.cfg, world.clock) == 2 and "PROBLEM  Metaculus" in capsys.readouterr().out


@pytest.mark.parametrize("status", [401, 403])
def test_the_check_command_names_a_wrong_token(world, capsys, status):
    from forecast_bot.__main__ import check

    world.metaculus.refusal = status
    assert check(replace(world.cfg, keys={**world.cfg.keys, "metaculus": "nope-nope-nope"}), world.clock) == 2
    assert "METACULUS_TOKEN was refused" in capsys.readouterr().out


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


def unusable(ok):
    """A model that researches normally but never gives a readable forecast."""

    def answer(model, prompt, body):
        last = body["contents"][-1]["parts"][0]["text"]
        return "garbage" if "Forecast now" in last or "could not be used" in last else ok(model, prompt, body)

    return answer


def test_a_question_that_keeps_failing_is_dropped_after_three_tries(world):
    world.metaculus.tournaments["test-cup"] = [recorded_post("binary", open_for_hours=9)]
    world.llm.script = unusable(world.llm.script)
    for _ in range(3):
        assert world.go().abstained
        world.clock.t += 51 * 60
    before = world.model_calls()
    report = world.go()
    assert world.model_calls() == before and report.abstained == [] and world.metaculus.accepted == []


def test_failed_questions_are_not_retried_at_once(world):
    """Three quick tries could all fall into the same outage of a source."""
    world.metaculus.tournaments["test-cup"] = [recorded_post("binary")]
    good, world.llm.script = world.llm.script, unusable(world.llm.script)
    assert world.go().abstained
    before = world.model_calls()
    report = world.go()
    assert world.model_calls() == before and len(report.deferred) == 1
    world.clock.t += 26 * 60
    world.llm.script = good
    assert len(world.go().submitted) == 1


def test_a_failed_question_that_closes_soon_is_retried_at_once(world):
    world.metaculus.tournaments["test-cup"] = [recorded_post("binary", open_for_hours=0.7)]
    good, world.llm.script = world.llm.script, unusable(world.llm.script)
    assert world.go().abstained
    world.llm.script = good
    assert len(world.go().submitted) == 1


def test_an_outage_of_the_model_service_uses_up_no_tries(world):
    world.metaculus.tournaments["test-cup"] = [recorded_post("binary")]
    good, world.llm.script = world.llm.script, lambda *a: (503, {})
    for _ in range(4):
        assert world.go().deferred
    world.llm.script = good
    assert len(world.go().submitted) == 1


def test_live_runs_keep_quota_back_for_later_questions(world):
    """Checks the wiring, not only the planner: a scarce day must not be spent on one question."""
    world.metaculus.tournaments["test-cup"] = [recorded_post("binary")]
    models = tuple(replace(m, daily=5) for m in world.cfg.models)
    scarce = replace(world.cfg, models=models, forecast=replace(world.cfg.forecast, expected_per_day=1000))
    assert "plan lean" in " ".join(world.go(cfg=scarce).lines)
    world.metaculus.tournaments["test-cup"] = [recorded_post("numeric")]
    assert "plan lean" not in " ".join(
        world.go(cfg=replace(scarce, forecast=world.cfg.forecast), mode="test").lines
    )


def test_every_forecast_setting_reaches_the_forecaster(world, monkeypatch):
    import forecast_bot.runner as module

    seen = {}
    real = module.Forecaster

    def spy(*args, **kw):
        seen.update(kw)
        return real(*args, **kw)

    monkeypatch.setattr(module, "Forecaster", spy)
    settings = replace(
        world.cfg.forecast,
        min_members=2,
        minutes_per_question=9,
        calls_per_turn=3,
        expected_per_day=4,
        binary_low=0.03,
        python=False,
    )
    world.go(cfg=replace(world.cfg, forecast=settings))
    assert (seen["min_members"], seen["minutes"], seen["calls_per_turn"], seen["expected_per_day"]) == (
        2,
        9,
        3,
        4,
    )
    assert seen["limits"].binary_low == 0.03 and seen["plans"] == world.cfg.plans
    assert seen["python"] is False and world.cfg.forecast.python is True


def test_a_renamed_contest_is_still_found_by_its_number(world):
    world.metaculus.tournaments["33232"] = world.metaculus.tournaments.pop("test-cup")
    contest = replace(world.cfg.tournaments[0], slug="old-name", project_id=33232)
    assert len(world.go(cfg=replace(world.cfg, tournaments=(contest,))).submitted) == 5


def test_a_single_question_gets_two_independent_researchers(world):
    world.metaculus.tournaments["test-cup"] = [recorded_post("binary")]
    report = world.go()
    assert "plan full, 5 of 5 forecasts" in " ".join(report.lines)
    assert world.metaculus.comments[0]["text"].count("(did the research)") == 2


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
    for secret in (FakeMetaculus.TOKEN, FakeLLM.KEY, "0.234", "23.4%", "status quo", "P50", "Mike Johnson"):
        assert secret not in text
    saved = "".join(p.read_text() for p in world.cfg.state_dir.rglob("*") if p.is_file())
    assert "0.234" not in saved and FakeLLM.KEY not in saved and FakeMetaculus.TOKEN not in saved


def test_the_same_forecasts_are_shown_in_a_private_terminal(world, capsys):
    """Makes sure that the test above would notice a leak."""
    world.go()
    assert "23.4%" in capsys.readouterr().out


def test_secrets_are_masked_even_when_something_prints_them(capsys):
    from forecast_bot.runner import Log

    log = Log(["hunter2-secret"], reveal=True, lines=[])
    log("failed with hunter2-secret inside")
    log.private("trace hunter2-secret")
    assert "hunter2" not in capsys.readouterr().out and "hunter2" not in log.lines[0]


# GitHub sends an email for every failed run, and there are almost a hundred runs a day. ---------------
@pytest.fixture
def on_github(monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")


@pytest.mark.parametrize("status", [401, 403])
def test_a_lasting_setup_problem_fails_one_run_a_day(world, on_github, status):
    world.metaculus.refusal = status
    broken = replace(world.cfg, keys={**world.cfg.keys, "metaculus": "expired-token-123"})
    codes = []
    for _ in range(5):
        codes.append(world.go(cfg=broken).exit_code)
        world.clock.t += 15 * 60
    assert codes == [2, 0, 0, 0, 0]
    world.clock.t += 24 * 3600
    report = world.go(cfg=broken)
    assert report.exit_code == 2 and "METACULUS_TOKEN" in " ".join(report.lines)


def test_a_new_problem_after_a_good_run_is_reported_at_once(world, on_github):
    broken = replace(world.cfg, keys={**world.cfg.keys, "metaculus": "expired-token-123"})
    assert world.go(cfg=broken).exit_code == 2
    assert world.go().exit_code == 0
    assert world.go(cfg=broken).exit_code == 2


def test_short_outages_stay_quiet_and_long_ones_are_reported_once(world, on_github):
    codes = []
    for _ in range(16):
        world.metaculus.fault("/users/me/", *[(503, {})] * 4)
        codes.append(world.go().exit_code)
        world.clock.t += 15 * 60
    assert codes[:12] == [0] * 12 and codes.count(1) == 1


def test_a_repository_without_secrets_is_quiet_until_it_is_set_up(world, on_github):
    report = world.go(cfg=replace(world.cfg, keys={}))
    assert report.exit_code == 0 and "not set up yet" in " ".join(report.lines)
    assert "METACULUS_TOKEN" in " ".join(report.lines) and "GEMINI_API_KEY" in " ".join(report.lines)


def test_by_hand_every_problem_shows_every_time(world):
    broken = replace(world.cfg, keys={**world.cfg.keys, "metaculus": "expired-token-123"})
    assert [world.go(cfg=broken).exit_code for _ in range(3)] == [2, 2, 2]
    assert world.go(cfg=replace(world.cfg, keys={})).exit_code == 2


def test_a_step_summary_is_written_on_github(world, monkeypatch, tmp_path):
    target = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(target))
    world.go()
    text = target.read_text()
    assert re.search(r"submitted\W+5", text, re.I) and "0.234" not in text


def test_two_runs_at_once_are_prevented(world):
    from forecast_bot.state import RunLock

    with RunLock(world.cfg.state_dir):
        report = world.go()
    assert report.exit_code == 0 and world.model_calls() == 0 and "another run" in " ".join(report.lines)


def test_every_question_type_is_covered():
    assert set(TYPES) == {"binary", "multiple_choice", "numeric", "date", "discrete"}
