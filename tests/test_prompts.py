"""What the models are told has to match what the parser accepts and the platform scores."""

from __future__ import annotations

import json
import re

import pytest
from conftest import TYPES

from forecast_bot.parsing import parse_forecast
from forecast_bot.prompts import forecast_request, researcher_system


def request(question, clock, kind):
    return forecast_request(question(kind), clock.now())


@pytest.mark.parametrize("kind", TYPES)
def test_the_answer_format_contains_no_numbers_to_anchor_on(kind, question, clock):
    shape = request(question, clock, kind).split("ANSWER FORMAT")[1].split("\n}")[0]
    values = re.findall(r'":\s*([^{\n]+?),?\n', shape + "\n")
    assert values and all(v.startswith(("<", '"<')) for v in values), values


@pytest.mark.parametrize("kind", TYPES)
def test_filling_in_the_shown_format_gives_a_usable_forecast(kind, question, clock):
    q = question(kind)
    shape = request(question, clock, kind).split("ANSWER FORMAT")[1]
    shape = shape[shape.index("{") : shape.index("\n}") + 2]
    n = len(q.options) or (q.bins or 0)
    levels = iter(range(1, 14))
    filled = re.sub(
        r'"(\d[\d.]*)": <value>',
        lambda m: f'"{m[1]}": {q.range_min + (q.range_max - q.range_min) * next(levels) / 14}',
        shape,
    )
    filled = re.sub(r"<date>", lambda _: json.dumps(f"20{30 + 2 * next(levels)}-01-01"), filled)
    filled = filled.replace('_range": <probability>', '_range": 0.0')
    filled = filled.replace("<probability>", "0.3" if kind == "binary" else str(1 / max(n, 1)))
    parse_forecast(filled, q)


def test_small_discrete_questions_speak_of_outcomes_not_percentiles(question, clock):
    text = request(question, clock, "discrete")
    assert "percentile" not in text.lower() and "above 7 " in text and "7.5" not in text


def test_the_hard_floor_is_only_mentioned_for_yes_or_no_questions(question, clock):
    assert "0.01" in request(question, clock, "binary")
    assert not any("0.01" in request(question, clock, kind) for kind in TYPES if kind != "binary")


def test_the_time_left_is_stated(question, clock):
    from datetime import UTC, datetime

    clock.t = datetime.now(UTC).timestamp()
    assert "expected to resolve in 20 days" in request(question, clock, "binary")


def test_every_tool_in_the_manual_exists_and_the_other_way_round():
    from forecast_bot.tools import SPECS, Toolbox

    named = set(re.findall(r"^(\w+)\(", SPECS, re.M))
    assert named == {"web_search", "news", "read_page", "wikipedia", "markets", "data_series", "calculate"}
    assert all(hasattr(Toolbox, f"_{n}") for n in named)
    assert "{" in researcher_system(SPECS, 8, 5) and "{{" not in researcher_system(SPECS, 8, 5)
