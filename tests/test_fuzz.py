"""Models can answer with anything. Whatever they send, the bot must cope with it."""

from __future__ import annotations

import contextlib
import json
import random

import pytest
from conftest import TYPES
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from server_rules import forecast_errors
from test_agent import Box, Model

from forecast_bot.agent import investigate
from forecast_bot.forecaster import Forecaster
from forecast_bot.parsing import ParseError, parse_forecast

FIXTURE = [HealthCheck.function_scoped_fixture, HealthCheck.too_slow]
scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-(10**20), 10**20),
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=12),
    st.sampled_from(["12%", "1,200.5", "$3.4 million", "2031-05-06", "-0.0", "1e999", "NaN", "−5", "ten"]),
)
keys = st.one_of(
    st.sampled_from(
        [
            "5",
            "10",
            "50",
            "90",
            "97.5",
            "0",
            "100",
            "1",
            "2",
            "3",
            "4",
            "6",
            "7",
            "Less than 10",
            "Greater than 10",
            "0.5",
        ]
    ),
    st.text(max_size=8),
)
values = st.recursive(
    scalars,
    lambda inner: st.one_of(st.lists(inner, max_size=4), st.dictionaries(keys, inner, max_size=9)),
    max_leaves=15,
)
fields = (
    "rationale",
    "probability",
    "probabilities",
    "percentiles",
    "probability_below_range",
    "probability_above_range",
)
answers = st.fixed_dictionaries(
    {}, optional=dict.fromkeys(fields, st.one_of(values, st.dictionaries(keys, scalars, max_size=9)))
)


@pytest.mark.parametrize("kind", TYPES)
@settings(max_examples=250, deadline=None, suppress_health_check=FIXTURE)
@given(answer=answers)
def test_any_json_is_either_a_valid_forecast_or_a_clear_error(kind, question, post, answer):
    q = question(kind)
    try:
        value = parse_forecast(json.dumps(answer), q).value
    except ParseError as e:
        assert str(e)
        return
    if kind in ("numeric", "date", "discrete"):
        assert forecast_errors(post(kind)["question"], Forecaster._payload(q, value)) == []
    elif kind == "binary":
        assert 0 <= value <= 1
    else:
        assert set(value) == set(q.options) and sum(value.values()) == pytest.approx(1)


def damaged_answer(q, rnd: random.Random) -> dict:
    """A sensible answer for the question's type in one of the shapes models use, often with some damage."""
    scale = rnd.choice([1, 100])
    if q.type == "binary":
        return {"probability": rnd.choice([rnd.random(), f"{rnd.random():.0%}", rnd.uniform(1, 99)])}
    if q.type == "multiple_choice" or (q.type == "discrete" and rnd.random() < 0.5):
        names = list(q.options) or [f"{o:g}" for o in q.outcomes()]
        raw = [rnd.random() ** 3 + 1e-3 for _ in names]
        answer: dict = {
            "probabilities": {n: round(scale * r / sum(raw), 3) for n, r in zip(names, raw, strict=True)}
        }
        entries = answer["probabilities"]
    else:
        span = q.range_max - q.range_min
        middle, width = q.range_min + span * rnd.uniform(-0.2, 1.2), span * 10 ** rnd.uniform(-4, 0)
        levels = sorted(
            rnd.sample(
                [1, 2.5, 5, 10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 95, 97.5, 99], rnd.randint(3, 13)
            )
        )
        points = {str(p): middle + width * (p - 50) / 50 for p in levels}
        answer = {
            "percentiles": {
                p: q.format_value(v) if q.type == "date" else rnd.choice([v, f"{v:,.4f}"])
                for p, v in points.items()
            }
        }
        entries = answer["percentiles"]
        for name in ("probability_below_range", "probability_above_range"):
            if rnd.random() < 0.4:
                answer[name] = rnd.choice([rnd.random() / 5, f"{rnd.randint(2, 20)}%", 0, None])
    if rnd.random() < 0.5:
        victim = rnd.choice(list(entries))
        damage = rnd.choice(["drop", None, "n/a", -1, 1e30, float("nan"), "12 or 13", [1], True, 0.0001])
        entries.pop(victim) if damage == "drop" else entries.update({victim: damage})
    return answer


@pytest.mark.parametrize("kind", TYPES)
def test_damaged_answers_are_repaired_or_refused_but_never_sent_broken(kind, question, post):
    q, raw, rnd = question(kind), post(kind)["question"], random.Random(kind)
    valid = refused = 0
    for _ in range(600):
        answer = damaged_answer(q, rnd)
        try:
            value = parse_forecast(json.dumps(answer), q).value
        except ParseError:
            refused += 1
            continue
        valid += 1
        combined = Forecaster(None, None, plans=())._combine(q, [value])
        assert forecast_errors(raw, Forecaster._payload(q, combined)) == [], answer
    assert valid > 150, "the test must reach the part that builds forecasts"
    assert refused > 20 or kind == "binary"


@settings(max_examples=300, deadline=None, suppress_health_check=FIXTURE)
@given(
    text=st.text(alphabet=st.sampled_from(list('{}[]":,.\\/`\n 0123456789abcjsonprobility%-')), max_size=200)
)
def test_any_text_is_survived(question, text):
    for kind in TYPES:
        with contextlib.suppress(ParseError):
            parse_forecast(text, question(kind))


def test_deeply_nested_and_very_long_answers_are_survived(question):
    for text in (
        "{" * 50_000,
        '{"a":' * 5_000 + "1" + "}" * 5_000,
        "[" * 100_000,
        '"' * 9_999,
        '{"probability": 0.' + "3" * 100_000 + "}",
    ):
        with contextlib.suppress(ParseError):
            parse_forecast(text, question("binary"))


@settings(max_examples=200, deadline=None, suppress_health_check=FIXTURE)
@given(
    replies=st.lists(
        st.fixed_dictionaries(
            {}, optional=dict.fromkeys(("notes", "calls", "done", "findings", "tool", "args"), values)
        ),
        min_size=1,
        max_size=4,
    )
)
def test_the_research_loop_survives_any_json(question, clock, replies):
    research = investigate(
        question("binary"), Model(*replies), Box(), turns=4, deadline=clock.time() + 600, clock=clock
    )
    assert research.transcript()
