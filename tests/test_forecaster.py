"""From a question to one combined forecast, or a decision to stay out."""

from __future__ import annotations

import json
import threading

import pytest
from server_rules import forecast_errors
from test_agent import DONE, Box

from forecast_bot.forecaster import Abstain, Forecaster, Plan, choose_plan
from forecast_bot.llm import NoModelAvailable, Reply

FULL, STANDARD, LEAN = Plan("full", 2, 8, 3), Plan("standard", 1, 8, 4), Plan("lean", 1, 4, 2)
PLANS = (FULL, STANDARD, LEAN)


def test_the_richest_affordable_plan_is_chosen():
    assert (FULL.cost, STANDARD.cost, LEAN.cost) == (21, 13, 7)
    assert choose_plan(PLANS, capacity=100, waiting=1) is FULL
    assert choose_plan(PLANS, capacity=30, waiting=2) is STANDARD
    assert choose_plan(PLANS, capacity=16, waiting=2) is LEAN
    assert choose_plan(PLANS, capacity=7, waiting=5) is LEAN, "do the most urgent one properly, defer the rest"
    assert choose_plan(PLANS, capacity=6, waiting=1) is None


class LLM:
    """Answers research calls with DONE and forecast calls from a list, one per member."""

    def __init__(self, forecasts, capacity=100, models=("m1", "m2", "m3", "m4", "m5")):
        self.forecasts, self.cap, self.models = list(forecasts), capacity, models
        self.asked, self.lock = [], threading.Lock()

    def capacity(self):
        return self.cap

    def available(self, role):
        return [type("M", (), {"id": m})() for m in self.models]

    def complete(self, role, system, messages, prefer=None, **kw):
        last = messages[-1]["text"]
        if "Forecast now" not in last and "could not be used" not in last:
            return Reply(text=json.dumps(DONE), model="m1")
        with self.lock:
            self.asked.append((role, prefer, messages))
            item = self.forecasts.pop(0) if self.forecasts else None
        if item is None or isinstance(item, Exception):
            raise item or NoModelAvailable("quota")
        return Reply(text=item if isinstance(item, str) else json.dumps(item), model=(prefer or ["m1"])[0])


def make(llm, clock, **kw):
    return Forecaster(llm, lambda q: Box(), clock, plans=(kw.pop("plan", STANDARD),), **kw)


def p(x):
    return {"rationale": f"because {x}", "probability": x}


def test_binary_forecast_is_the_mean_of_independent_members(question, clock):
    llm = LLM([p(0.1), p(0.2), p(0.3), p(0.2), p(0.7)])
    out = make(llm, clock).forecast(question("binary"))
    assert out.payload == {"probability_yes": pytest.approx(0.3)}
    assert len(out.members) == 5
    assert len({tuple(prefer) for _, prefer, _ in llm.asked[1:]}) == 4, "the other members use different models first"


def test_the_researcher_forecasts_from_its_own_conversation(question, clock):
    llm = LLM([p(0.2)] * 5)
    make(llm, clock).forecast(question("binary"))
    assert len(llm.asked[0][2]) >= 3, "first member continues the research conversation"
    assert len(llm.asked[1][2]) == 1 and "opening fact" in llm.asked[1][2][0]["text"], "others read the full material"


def test_members_do_not_see_each_other(question, clock):
    llm = LLM([p(0.11), p(0.12), p(0.13), p(0.14), p(0.15)])
    make(llm, clock).forecast(question("binary"))
    assert all("because 0.1" not in m["text"] for _, _, msgs in llm.asked for m in msgs)


def test_one_bad_member_does_not_sink_the_question(question, clock):
    llm = LLM([p(0.2), "garbage", "garbage again", p(0.4), p(0.3), p(0.3)])
    out = make(llm, clock).forecast(question("binary"))
    assert len(out.members) == 4


def test_an_unusable_answer_is_sent_back_once_with_the_reason(question, clock):
    llm = LLM([{"probability": 1}, p(0.95), p(0.9), p(0.9), p(0.9), p(0.9)])
    out = make(llm, clock).forecast(question("binary"))
    assert len(out.members) == 5
    assert any("could not be used" in m[-1]["text"] for _, _, m in llm.asked)


def test_too_few_members_means_no_forecast(question, clock):
    with pytest.raises(Abstain, match="2 of 5"):
        make(LLM([p(0.2), p(0.2)]), clock).forecast(question("binary"))


def test_no_capacity_means_no_forecast(question, clock):
    with pytest.raises(Abstain, match="quota"):
        make(LLM([p(0.2)] * 5, capacity=2), clock).forecast(question("binary"))


def test_failed_research_means_no_forecast(question, clock):
    from forecast_bot.tools import ToolResult

    llm = LLM([p(0.2)] * 5)
    fc = Forecaster(llm, lambda q: Box(opening=[ToolResult("failed", [], False)]), clock, plans=(STANDARD,))
    with pytest.raises(Abstain, match="research"):
        fc.forecast(question("binary"))
    assert llm.asked == []


def test_two_researchers_when_the_budget_allows(question, clock):
    llm = LLM([p(0.2)] * 5)
    out = make(llm, clock, plan=FULL).forecast(question("binary"))
    assert sum(m.own_research for m in out.members) == 2 and len(out.members) == 5


ANSWERS = {
    "multiple_choice": {"probabilities": {"Less than 10": 0.2, "10": 0.5, "More than 10": 0.3}},
    "discrete": {"probabilities": {str(i): v for i, v in enumerate([0.4, 0.3, 0.1, 0.05, 0.05, 0.03, 0.02, 0.02])}, "probability_above_range": 0.03},
    "date": {"percentiles": {"5": "2028-01-01", "25": "2034-01-01", "50": "2042-01-01", "75": "2055-01-01", "95": "2070-01-01"}, "probability_above_range": 0.05},
}


@pytest.mark.parametrize("kind", ["multiple_choice", "discrete", "date", "numeric"])
def test_every_type_gives_a_payload_the_server_accepts(kind, question, clock, post):
    q = question(kind)
    span = (q.range_max or 0) - (q.range_min or 0)
    answer = ANSWERS.get(kind) or {"percentiles": {str(x): q.range_min + span * x / 100 for x in (5, 10, 25, 50, 75, 90, 95)}}
    if kind == "multiple_choice":
        answer = {"probabilities": dict(zip(q.options, (0.2, 0.5, 0.3), strict=True))}
    out = make(LLM([{"rationale": "r", **answer}] * 5), clock).forecast(q)
    assert forecast_errors(post(kind)["question"], out.payload) == []


def test_the_comment_explains_the_forecast_and_stays_reasonably_short(question, clock):
    llm = LLM([{"rationale": "Long reasoning. " * 2000, "probability": 0.2}] * 5)
    out = make(llm, clock).forecast(question("binary"))
    assert "20.0%" in out.comment and "https://a.example" in out.comment
    assert "automated" in out.comment.lower() and "Long reasoning" in out.comment
    assert len(out.comment) <= 9000


def test_time_runs_out(question, clock):
    q = question("binary")
    clock.t = q.close_time.timestamp() - 60
    with pytest.raises(Abstain, match="clos"):
        make(LLM([p(0.2)] * 5), clock).forecast(q)
