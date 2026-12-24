"""The hard limits: per minute, per day, per run, and never any money."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from fakes import FakeClock

from forecast_bot.budget import Budget, CostGuard, Limits, Model, ModelExhausted, RunLimitReached, pacific_day
from forecast_bot.state import State

A = Model(id="flash-a", provider="gemini", roles=("agent", "forecast"), rpm=3, daily=5)
B = Model(id="flash-b", provider="gemini", roles=("forecast",), rpm=100, daily=5)


def make(clock, state=None, **limits):
    return Budget(Limits(**limits), state or State(None), clock)


def spend(budget, model, n, cost=0.0):
    for _ in range(n):
        budget.reserve(model)
        budget.record(model, cost)


def test_requests_per_minute_are_spaced_out(clock):
    budget = make(clock)
    spend(budget, A, 3)
    assert sum(clock.slept) == 0
    budget.reserve(A)
    assert 59 <= sum(clock.slept) <= 61, "the fourth call in a minute has to wait for the window to move"


def test_a_wait_that_would_miss_the_deadline_is_refused(clock):
    budget = make(clock)
    spend(budget, A, 3)
    with pytest.raises(ModelExhausted):
        budget.reserve(A, deadline=clock.time() + 10)
    assert clock.slept == []


def test_run_limit_is_a_hard_stop(clock):
    budget = make(clock, requests_per_run=4)
    spend(budget, B, 4)
    with pytest.raises(RunLimitReached):
        budget.reserve(B)


def test_daily_limit_survives_a_restart_and_resets_at_pacific_midnight(clock, tmp_path):
    path = tmp_path / "state.json"
    state = State(path)
    spend(make(clock, state, requests_per_day=6), B, 6)
    state.save()
    later = make(clock, State(path), requests_per_day=6)
    with pytest.raises(RunLimitReached, match="day"):
        later.reserve(B)
    clock.t = datetime(2027, 1, 21, 7, 59, tzinfo=UTC).timestamp()  # 23:59 in California
    with pytest.raises(RunLimitReached):
        later.reserve(B)
    clock.t = datetime(2027, 1, 21, 8, 1, tzinfo=UTC).timestamp()  # 00:01 in California
    later.reserve(B)


def test_pacific_day_handles_summer_time():
    assert pacific_day(datetime(2027, 7, 1, 6, 59, tzinfo=UTC).timestamp()) == "2027-06-30"
    assert pacific_day(datetime(2027, 7, 1, 7, 1, tzinfo=UTC).timestamp()) == "2027-07-01"


def test_a_model_that_hit_its_daily_quota_is_left_alone_until_the_reset(clock, tmp_path):
    state = State(tmp_path / "s.json")
    budget = make(clock, state)
    spend(budget, A, 2)
    budget.mark_exhausted(A)
    assert not budget.available(A) and budget.available(B)
    with pytest.raises(ModelExhausted):
        budget.reserve(A)
    clock.t += 86400
    assert budget.available(A)


def test_capacity_learns_the_real_daily_quota(clock):
    budget = make(clock)
    assert budget.capacity([A, B]) == 10
    spend(budget, B, 3)
    budget.mark_exhausted(B)
    assert budget.capacity([A, B]) == 5
    clock.t += 86400
    assert budget.capacity([B]) == 3, "tomorrow's plan uses what was observed, not what was assumed"


def test_capacity_grows_when_the_assumption_was_too_low(clock):
    budget = make(clock)
    spend(budget, B, 9)  # assumed 5, got 9 without a refusal
    clock.t += 86400
    assert budget.capacity([B]) >= 9


def test_paid_models_are_refused_by_default(clock):
    paid = Model(id="frontier", provider="openai", roles=("forecast",), free=False)
    with pytest.raises(CostGuard):
        make(clock).reserve(paid)


def test_any_reported_cost_trips_the_guard_for_good(clock, tmp_path):
    state = State(tmp_path / "s.json")
    budget = make(clock, state)
    budget.reserve(B)
    with pytest.raises(CostGuard):
        budget.record(B, 0.0004)
    with pytest.raises(CostGuard):
        budget.reserve(A)
    state.save()
    with pytest.raises(CostGuard):
        make(clock, State(tmp_path / "s.json")).reserve(A)


def test_an_explicit_allowance_permits_spending_up_to_the_cap(clock):
    paid = Model(id="frontier", provider="openai", roles=("forecast",), rpm=100, free=False)
    budget = make(clock, max_usd=0.05)
    spend(budget, paid, 4, cost=0.01)
    with pytest.raises(CostGuard):
        spend(budget, paid, 2, cost=0.01)


def test_a_damaged_state_file_starts_clean_instead_of_crashing(tmp_path):
    path = tmp_path / "state.json"
    path.write_text('{"usage": ')
    state = State(path)
    assert state.data["usage"] == {} and (tmp_path / "state.json.damaged").exists()


def test_state_is_written_atomically(tmp_path):
    state = State(tmp_path / "deep" / "state.json")
    state.data["usage"]["x"] = 1
    state.save()
    assert State(tmp_path / "deep" / "state.json").data["usage"]["x"] == 1
    assert [p.name for p in (tmp_path / "deep").iterdir()] == ["state.json"]


def test_budget_is_thread_safe(clock):
    from concurrent.futures import ThreadPoolExecutor

    budget = make(FakeClock(), requests_per_run=50)
    ok = []

    def one(_):
        try:
            budget.reserve(B)
            ok.append(1)
        except RunLimitReached:
            pass

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(one, range(200)))
    assert len(ok) == 50
