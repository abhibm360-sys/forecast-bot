"""Reading a forecast out of whatever text a model sends back."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from forecast_bot.parsing import ParseError, extract_json, parse_forecast


@pytest.mark.parametrize(
    "text",
    [
        '{"probability": 0.07}',
        'Reasoning first.\n```json\n{"probability": 0.07}\n```\nThanks!',
        'Draft {"probability": 0.5} and then my final answer: {"probability": 0.07}',
        '{"probability": 0.07,}',
        '```\n{\n  // final\n  "probability": 0.07\n}\n```',
        'Set {a, b} aside. {"probability": "7%"}',
        '{"probability": "0.07"}',
        '{"probability": 7}',
    ],
)
def test_binary_answers_in_many_shapes(text, question):
    assert parse_forecast(text, question("binary")).value == pytest.approx(0.07)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "no json here",
        '{"probability": null}',
        '{"probability": 1}',
        '{"probability": 140}',
        '{"probability": -0.2}',
        '{"p": 0.3}',
        '{"probability": "likely"}',
    ],
)
def test_unclear_binary_answers_are_refused(text, question):
    """1 could mean 1% or 100%, so it is refused and the model is asked again."""
    with pytest.raises(ParseError):
        parse_forecast(text, question("binary"))


def test_nested_json_returns_the_outer_object():
    assert extract_json('x {"a": {"b": 1}, "c": [1, {"d": 2}]} y')["c"][1] == {"d": 2}


def test_braces_inside_strings_do_not_confuse_the_reader():
    assert extract_json('{"notes": "use } and { freely", "done": true}')["done"] is True


def options_answer(question, probs):
    q = question("multiple_choice")
    return q, json.dumps({"probabilities": dict(zip(q.options, probs, strict=True))})


def test_multiple_choice(question):
    q, text = options_answer(question, [0.2, 0.5, 0.3])
    assert parse_forecast(text, q).value == pytest.approx(dict(zip(q.options, [0.2, 0.5, 0.3], strict=True)))


def test_multiple_choice_percentages_and_small_rounding_errors(question):
    q, text = options_answer(question, [20, 50, 31])
    value = parse_forecast(text, q).value
    assert sum(value.values()) == pytest.approx(1) and value[q.options[1]] == pytest.approx(50 / 101)


def test_multiple_choice_names_may_differ_in_case_and_spacing(question):
    q = question("multiple_choice")
    text = json.dumps(
        {"probabilities": {f"  {o.upper()} ": p for o, p in zip(q.options, [0.2, 0.5, 0.3], strict=True)}}
    )
    assert list(parse_forecast(text, q).value) == list(q.options)


@pytest.mark.parametrize("probs", [[0.1, 0.1, 0.1], [0.9, 0.9, 0.9], [0.5, -0.1, 0.6]])
def test_multiple_choice_that_does_not_add_up_is_refused(probs, question):
    q, text = options_answer(question, probs)
    with pytest.raises(ParseError):
        parse_forecast(text, q)


def test_multiple_choice_with_a_missing_or_invented_option_is_refused(question):
    q = question("multiple_choice")
    with pytest.raises(ParseError, match="missing"):
        parse_forecast(json.dumps({"probabilities": {q.options[0]: 1.0}}), q)
    with pytest.raises(ParseError, match="unknown"):
        parse_forecast(json.dumps({"probabilities": {**dict.fromkeys(q.options, 0.3), "Aliens": 0.1}}), q)


def percentiles(q, lo, hi):
    return {str(p): lo + (hi - lo) * p / 100 for p in (2.5, 5, 10, 25, 50, 75, 90, 95, 97.5)}


def test_numeric_percentiles_with_thousands_separators(question):
    q = replace(question("numeric"), range_min=0.0, range_max=2_000_000.0)
    text = json.dumps(
        {"percentiles": {k: f"{v:,.1f}" for k, v in percentiles(q, 500_000, 1_500_000).items()}}
    )
    got = parse_forecast(text, q)
    assert len(got.value) == 201 and got.value[100] == pytest.approx(0.5, abs=0.02)


def test_numeric_tail_probabilities_are_used(question):
    q = replace(question("numeric"), range_min=0.0, range_max=100.0, open_lower=True, open_upper=True)
    text = json.dumps(
        {
            "probability_below_range": 0.0,
            "probability_above_range": "30%",
            "percentiles": percentiles(q, 40, 130),
        }
    )
    assert 1 - parse_forecast(text, q).value[-1] == pytest.approx(0.30, abs=0.02)


def test_small_discrete_questions_take_one_probability_per_outcome(question):
    q = question("discrete")
    probs = {"0": 0.4, "1": 0.3, "2": 0.1, "3": 0.05, "4": 0.05, "5": 0.03, "6": 0.02, "7": 0.02}
    got = parse_forecast(json.dumps({"probabilities": probs, "probability_above_range": 0.03}), q)
    assert got.value[1] - got.value[0] == pytest.approx(0.4, abs=0.02)


def test_small_discrete_questions_also_accept_percentiles(question):
    q = question("discrete")
    assert len(parse_forecast(json.dumps({"percentiles": percentiles(q, 0, 5)}), q).value) == 9


def test_discrete_with_a_missing_outcome_is_refused(question):
    with pytest.raises(ParseError, match="missing"):
        parse_forecast(json.dumps({"probabilities": {"0": 1.0}}), question("discrete"))


def test_date_percentiles(question):
    q = question("date")
    text = json.dumps(
        {
            "percentiles": {"10": "2031-01-01", "50": "2042-06-15", "90": "2065-12-31T00:00:00Z"},
            "probability_above_range": 0.05,
        }
    )
    got = parse_forecast(text, q)
    assert len(got.value) == 201 and got.value[0] == 0.0


def test_error_messages_tell_the_model_what_to_fix(question):
    with pytest.raises(ParseError) as e:
        parse_forecast('{"percentiles": {"10": 5}}', question("numeric"))
    assert "percentile" in str(e.value).lower() and len(str(e.value)) < 400
