"""From a question to one combined forecast, or a decision to stay out."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime

import pytest
from server_rules import forecast_errors
from test_agent import DONE, Box

from forecast_bot.forecaster import Abstain, Forecaster, Plan, choose_plan
from forecast_bot.llm import NoModelAvailable, Reply


@pytest.fixture(autouse=True)
def _today(clock):
    clock.t = datetime.now(UTC).timestamp()  # the recorded questions are re-dated to be open now


FULL, STANDARD, LEAN = Plan("full", 2, 8, 3), Plan("standard", 1, 8, 4), Plan("lean", 1, 4, 2)
PLANS = (FULL, STANDARD, LEAN)


def test_the_richest_affordable_plan_is_chosen():
    assert (FULL.cost, STANDARD.cost, LEAN.cost) == (21, 13, 7)
    assert choose_plan(PLANS, capacity=100, waiting=1) is FULL
    assert choose_plan(PLANS, capacity=30, waiting=2) is STANDARD
    assert choose_plan(PLANS, capacity=16, waiting=2) is LEAN
    assert choose_plan(PLANS, capacity=7, waiting=5) is LEAN, (
        "do the most urgent one properly, defer the rest"
    )
    assert choose_plan(PLANS, capacity=6, waiting=1) is None


def test_quota_is_kept_back_for_questions_that_have_not_opened_yet():
    """A day brings about eight questions; the first ones must not eat the whole free quota."""
    assert choose_plan(PLANS, capacity=100, waiting=1, expected=7) is FULL  # 21 + 7 x 7 = 70
    assert choose_plan(PLANS, capacity=65, waiting=1, expected=7) is STANDARD  # 13 + 49 = 62
    assert choose_plan(PLANS, capacity=50, waiting=1, expected=7) is LEAN
    assert choose_plan(PLANS, capacity=20, waiting=1, expected=7) is LEAN, (
        "an open question beats an expected one"
    )


@pytest.mark.parametrize("quota", [60, 100, 140, 400])
def test_a_whole_day_of_questions_gets_served(quota):
    left, served = quota, []
    for i in range(8):
        plan = choose_plan(PLANS, capacity=left, waiting=1, expected=7 - i)
        if plan:
            served.append(plan.name)
            left -= plan.cost
    assert len(served) == 8, served


class LLM:
    """Answers research calls with DONE and forecast calls from a list, one per member."""

    def __init__(self, forecasts, capacity=100, models=("m1", "m2", "m3", "m4", "m5")):
        self.forecasts, self.cap, self.models = list(forecasts), capacity, models
        self.asked, self.python, self.lock = [], [], threading.Lock()

    def capacity(self):
        return self.cap

    def available(self, role):
        return [type("M", (), {"id": m})() for m in self.models]

    def complete(self, role, system, messages, prefer=None, python="", **kw):
        last = messages[-1]["text"]
        if "Forecast now" not in last and "could not be used" not in last:
            return Reply(text=json.dumps(DONE), model="m1")
        with self.lock:
            self.asked.append((role, prefer, messages))
            self.python.append(bool(python))
            item = self.forecasts.pop(0) if self.forecasts else None
        if item is None or isinstance(item, Exception):
            raise item or NoModelAvailable("quota")
        text = item if isinstance(item, str) else json.dumps(item)
        return Reply(text=text, model=(prefer or ["m1"])[0], python=bool(python))


def make(llm, clock, **kw):
    return Forecaster(llm, lambda q: Box(), clock, plans=(kw.pop("plan", STANDARD),), workers=1, **kw)


def p(x):
    return {"rationale": f"because {x}", "probability": x}


def test_binary_forecast_is_the_mean_of_independent_members(question, clock):
    llm = LLM([p(0.1), p(0.2), p(0.3), p(0.2), p(0.7)])
    out = make(llm, clock).forecast(question("binary"))
    assert out.payload == {"probability_yes": pytest.approx(0.3)}
    assert len(out.members) == 5
    assert len({tuple(prefer) for _, prefer, _ in llm.asked[1:]}) == 4, (
        "the other members use different models first"
    )


def test_the_researcher_forecasts_from_its_own_conversation(question, clock):
    llm = LLM([p(0.2)] * 5)
    make(llm, clock).forecast(question("binary"))
    assert len(llm.asked[0][2]) >= 3, "first member continues the research conversation"
    assert len(llm.asked[1][2]) == 1 and "opening fact" in llm.asked[1][2][0]["text"], (
        "others read the full material"
    )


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
    with pytest.raises(Abstain, match="quota") as e:
        make(LLM([p(0.2)] * 5, capacity=2), clock).forecast(question("binary"))
    assert e.value.quota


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


def test_two_researchers_never_share_a_source_label(question, clock):
    llm = LLM([p(0.2)] * 5)
    out = make(llm, clock, plan=FULL).forecast(question("binary"))
    material = llm.asked[-1][2][0]["text"]
    assert "[S1] A https://a.example" in material and "[T1] A https://a.example" in material
    assert out.comment.count("https://a.example") == 1, "one page is listed once in the comment"


ANSWERS = {
    "multiple_choice": {"probabilities": {"Less than 10": 0.2, "10": 0.5, "More than 10": 0.3}},
    "discrete": {
        "probabilities": {str(i): v for i, v in enumerate([0.4, 0.3, 0.1, 0.05, 0.05, 0.03, 0.02, 0.02])},
        "probability_above_range": 0.03,
    },
    "date": {
        "percentiles": {
            "5": "2028-01-01",
            "25": "2034-01-01",
            "50": "2042-01-01",
            "75": "2055-01-01",
            "95": "2070-01-01",
        },
        "probability_above_range": 0.05,
    },
}


@pytest.mark.parametrize("kind", ["multiple_choice", "discrete", "date", "numeric"])
def test_every_type_gives_a_payload_the_server_accepts(kind, question, clock, post):
    q = question(kind)
    span = (q.range_max or 0) - (q.range_min or 0)
    answer = ANSWERS.get(kind) or {
        "percentiles": {str(x): q.range_min + span * x / 100 for x in (5, 10, 25, 50, 75, 90, 95)}
    }
    if kind == "multiple_choice":
        answer = {"probabilities": dict(zip(q.options, (0.2, 0.5, 0.3), strict=True))}
    out = make(LLM([{"rationale": "r", **answer}] * 5), clock).forecast(q)
    assert forecast_errors(post(kind)["question"], out.payload) == []


def answer_for(q):
    span = (q.range_max or 0) - (q.range_min or 0)
    return ANSWERS.get(q.type) or {
        "percentiles": {str(x): q.range_min + span * x / 100 for x in (5, 25, 50, 75, 95)}
    }


@pytest.mark.parametrize("kind", ["numeric", "date", "discrete"])
@pytest.mark.parametrize("plan", PLANS, ids=lambda p: p.name)
def test_about_half_the_forecasters_calculate_a_distribution_in_python(kind, plan, question, clock):
    """Metaculus advises it for distributions. The others keep the pool from depending on it."""
    q = question(kind)
    llm = LLM([{"rationale": "r", **answer_for(q)}] * plan.members)
    out = make(llm, clock, plan=plan).forecast(q)
    share = sum(llm.python) / plan.members
    assert len(out.members) == plan.members and 0.5 < share < 0.7
    assert out.comment.count("(calculated in Python)") == sum(llm.python)


def test_python_is_for_distributions_only_and_can_be_switched_off(question, clock):
    yes_no, number = LLM([p(0.2)] * 5), LLM([{"rationale": "r", **answer_for(question("numeric"))}] * 5)
    out = make(yes_no, clock).forecast(question("binary"))
    make(number, clock, python=False).forecast(question("numeric"))
    assert not any(yes_no.python + number.python) and "Python" not in out.comment


def test_a_correction_is_asked_for_without_python(question, clock):
    q = question("numeric")
    llm = LLM(["garbage", *[{"rationale": "r", **answer_for(q)}] * 5])
    make(llm, clock).forecast(q)
    assert llm.python[:2] == [True, False] and "could not be used" in llm.asked[1][2][-1]["text"]


def test_the_comment_explains_the_forecast_and_stays_reasonably_short(question, clock):
    llm = LLM([{"rationale": "Long reasoning. " * 2000, "probability": 0.2}] * 5)
    out = make(llm, clock).forecast(question("binary"))
    assert "20.0%" in out.comment and "https://a.example" in out.comment
    assert "automated" in out.comment.lower() and "Long reasoning" in out.comment
    assert len(out.comment) <= 7000


def test_time_runs_out(question, clock):
    q = question("binary")
    clock.t = q.close_time.timestamp() - 60
    with pytest.raises(Abstain, match="clos"):
        make(LLM([p(0.2)] * 5), clock).forecast(q)
