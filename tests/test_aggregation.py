"""Combining independent forecasts, and keeping the result away from the extremes."""

from __future__ import annotations

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st
from server_rules import binary_errors, multiple_choice_errors

from forecast_bot.aggregation import Limits, pool_binary, pool_options

LIMITS = Limits()


def test_binary_pool_is_the_mean():
    assert pool_binary([0.1, 0.2, 0.6], LIMITS) == pytest.approx(0.3)


def test_one_confident_member_cannot_push_the_pool_to_an_extreme():
    assert pool_binary([0.001, 0.4, 0.4, 0.4], LIMITS) > 0.25


@pytest.mark.parametrize(
    ("members", "expected"), [([0.0, 0.0], 0.02), ([1.0, 1.0, 1.0], 0.98), ([0.015], 0.02)]
)
def test_binary_limits(members, expected):
    assert pool_binary(members, LIMITS) == pytest.approx(expected)


@pytest.mark.parametrize("bad", [[], [math.nan], [0.5, math.inf], [1.2], [-0.1, 0.5]])
def test_binary_pool_refuses_nonsense(bad):
    with pytest.raises(ValueError):
        pool_binary(bad, LIMITS)


@given(st.lists(st.floats(0, 1), min_size=1, max_size=12))
def test_any_binary_pool_is_accepted(members):
    p = pool_binary(members, LIMITS)
    assert binary_errors(p) == [] and LIMITS.binary_low <= p <= LIMITS.binary_high


def test_option_pool_keeps_names_and_order_and_sums_to_one():
    options = ["Less than 10", "10", "More than 10"]
    pooled = pool_options(
        [dict(zip(options, v, strict=True)) for v in ([0.2, 0.5, 0.3], [0.4, 0.4, 0.2])], options, LIMITS
    )
    assert list(pooled) == options
    assert list(pooled.values()) == pytest.approx([0.3, 0.45, 0.25])
    assert math.fsum(pooled.values()) == pytest.approx(1, abs=1e-12)


def test_option_floor_costs_only_the_options_below_it():
    options = ["a", "b", "c"]
    pooled = pool_options([{"a": 1.0, "b": 0.0, "c": 0.0}], options, LIMITS)
    assert pooled["b"] == pytest.approx(LIMITS.option_floor, rel=0.05)
    assert pooled["a"] > 0.97


def test_option_pool_refuses_missing_names():
    with pytest.raises(ValueError, match="options"):
        pool_options([{"a": 1.0}], ["a", "b"], LIMITS)
    with pytest.raises(ValueError):
        pool_options([], ["a"], LIMITS)
    with pytest.raises(ValueError):
        pool_options([{"a": math.nan, "b": 1.0}], ["a", "b"], LIMITS)


@given(st.integers(2, 60), st.integers(1, 6), st.randoms(use_true_random=False))
def test_any_option_pool_is_accepted(n, k, rnd):
    options = [f"option {i}" for i in range(n)]
    members = []
    for _ in range(k):
        raw = [rnd.random() ** 6 + 1e-9 for _ in options]
        members.append({o: v / sum(raw) for o, v in zip(options, raw, strict=True)})
    pooled = pool_options(members, options, LIMITS)
    assert multiple_choice_errors(pooled, options) == []
    for o in options:  # the reason for a mean: nobody's belief is dropped (the floors may take a tenth)
        assert pooled[o] >= 0.9 * max(m[o] for m in members) / k
