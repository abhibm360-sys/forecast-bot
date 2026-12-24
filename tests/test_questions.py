"""Parsing real recorded API posts into the bot's own Question type."""

from __future__ import annotations

import copy
import math

import pytest
from conftest import MANTIC, RECORDED, TYPES, recorded_post
from fakes import hide_like_the_gateway

from forecast_bot.questions import SkippedPost, parse_post


@pytest.mark.parametrize("kind", TYPES)
def test_recorded_posts_parse(kind):
    q = parse_post(RECORDED[kind], "cup")[0]
    raw = RECORDED[kind]["question"]
    assert (q.post_id, q.question_id, q.type) == (RECORDED[kind]["id"], raw["id"], kind)
    assert q.title == raw["title"] and q.resolution_criteria == raw["resolution_criteria"]
    assert q.close_time.tzinfo is not None
    assert q.url == f"https://www.metaculus.com/questions/{q.post_id}/"


@pytest.mark.parametrize("kind", TYPES)
def test_nothing_hidden_by_the_api_gateway_is_needed(kind):
    post = recorded_post(kind)
    full = parse_post(post, "cup")[0]
    shown = {**post, "question": hide_like_the_gateway(post["question"])}
    assert shown["question"]["aggregations"] is None and shown["question"]["possibilities"] is None
    assert parse_post(shown, "cup")[0] == full


def test_bins_default_to_200_and_discrete_keeps_its_own():
    assert parse_post(RECORDED["numeric"], "cup")[0].bins == 200
    assert parse_post(RECORDED["date"], "cup")[0].bins == 200
    assert parse_post(RECORDED["discrete"], "cup")[0].bins == 8
    assert parse_post(RECORDED["binary"], "cup")[0].bins is None


def test_existing_forecast_is_detected():
    assert parse_post(RECORDED["discrete"], "cup")[0].already_forecast  # recorded with its author's forecasts
    assert not parse_post(recorded_post("discrete"), "cup")[0].already_forecast


def test_history_alone_counts_as_forecast():
    post = recorded_post("binary")
    post["question"]["my_forecasts"] = {"history": [{"start_time": 1.0}], "latest": None}
    assert parse_post(post, "cup")[0].already_forecast


def test_group_posts_unpack_and_inherit_text():
    base = recorded_post("binary")
    sub = base.pop("question")
    for k in ("description", "resolution_criteria", "fine_print"):
        sub.pop(k, None)
    second = {**copy.deepcopy(sub), "id": sub["id"] + 1, "title": "Group title (March)", "label": "March"}
    base["group_of_questions"] = {
        "questions": [sub, second],
        "description": "shared background",
        "resolution_criteria": "shared criteria",
        "fine_print": "shared print",
    }
    qs = parse_post(base, "cup")
    assert [q.question_id for q in qs] == [sub["id"], sub["id"] + 1]
    assert {q.resolution_criteria for q in qs} == {"shared criteria"}
    assert qs[1].label == "March" and qs[0].post_id == qs[1].post_id
    assert all(q.in_group for q in qs)


@pytest.mark.parametrize("extra", [{"notebook": {}}, {"conditional": {"condition": {}}}, {}])
def test_unsupported_posts_are_skipped_with_a_reason(extra):
    post = recorded_post("binary")
    del post["question"]
    with pytest.raises(SkippedPost, match="unsupported|no question"):
        parse_post({**post, **extra}, "cup")


def test_unknown_question_type_is_skipped():
    post = recorded_post("binary")
    post["question"]["type"] = "essay"
    with pytest.raises(SkippedPost, match="essay"):
        parse_post(post, "cup")


def test_community_prediction_never_reaches_the_models():
    """The rules forbid copying it, so it must not be in anything a model reads."""
    post = recorded_post("binary")
    post["question"]["aggregations"]["recency_weighted"]["latest"] = {
        "centers": [0.123456],
        "means": [0.654321],
    }
    text = parse_post(post, "cup")[0].as_text()
    assert "0.123456" not in text and "0.654321" not in text and "community" not in text.lower()


@pytest.mark.parametrize("zero_point", [None, -5.0, 0.0])
def test_axis_round_trip_matches_the_platform_formula(zero_point):
    post = recorded_post("numeric")
    post["question"]["scaling"] = {"range_min": 10.0, "range_max": 1000.0, "zero_point": zero_point}
    q = parse_post(post, "cup")[0]
    assert q.location(10.0) == pytest.approx(0) and q.location(1000.0) == pytest.approx(1)
    for value in (10.0, 25.0, 333.0, 999.0):
        assert q.value_at(q.location(value)) == pytest.approx(value)
    if zero_point is not None:
        ratio = (1000 - zero_point) / (10 - zero_point)
        assert q.value_at(0.5) == pytest.approx(10 + 990 * (ratio**0.5 - 1) / (ratio - 1))


def test_values_at_or_below_the_zero_point_do_not_crash():
    post = recorded_post("numeric")
    post["question"]["scaling"] = {"range_min": 1.0, "range_max": 1000.0, "zero_point": 0.0}
    q = parse_post(post, "cup")[0]
    assert q.location(0.0) < 0 and math.isfinite(q.location(-3.0))


def test_discrete_outcomes_are_the_bin_centres():
    q = parse_post(recorded_post("discrete"), "cup")[0]
    assert q.outcomes() == [0, 1, 2, 3, 4, 5, 6, 7]


def test_date_axis_is_in_dates():
    q = parse_post(recorded_post("date"), "cup")[0]
    assert q.format_value(q.range_min).startswith("2025-01-01")
    assert "2025-01-01" in q.as_text()


def test_mantic_posts_parse_with_their_own_grid_sizes():
    got = {p["question"]["type"]: parse_post(p, "series")[0] for p in MANTIC}
    assert got["date"].bins == 12 and got["discrete"].bins == 450
    assert got["discrete"].multi_resolution is True
    quantitative = copy.deepcopy(next(p for p in MANTIC if p["question"]["type"] == "discrete"))
    quantitative["question"]["type"] = "quantitative"
    assert parse_post(quantitative, "series")[0].type == "numeric"
