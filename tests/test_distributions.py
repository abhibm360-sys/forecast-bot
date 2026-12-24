"""Every distribution the bot can build must pass an independent copy of the server's rules."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from conftest import MANTIC
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from server_rules import continuous_errors

from forecast_bot.distributions import (
    InvalidForecast,
    cdf_errors,
    cdf_from_masses,
    cdf_from_percentiles,
    pool_cdfs,
    quantile,
)
from forecast_bot.questions import parse_post

LEVELS = [0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975]


def ok(cdf, q):
    assert continuous_errors(cdf, q.bins, q.open_lower, q.open_upper) == []
    assert cdf_errors(cdf, q) == []


def normal_percentiles(mean, sd):
    from statistics import NormalDist

    return {p: NormalDist(mean, sd).inv_cdf(p) for p in LEVELS}


@pytest.fixture
def numeric(question):
    return replace(
        question("numeric"), range_min=0.0, range_max=100.0, zero_point=None, open_lower=True, open_upper=True
    )


def test_declared_percentiles_are_reproduced(numeric):
    want = normal_percentiles(40, 8)
    cdf = cdf_from_percentiles(want, numeric, below=0.0, above=0.0)
    ok(cdf, numeric)
    for p in (0.1, 0.3, 0.5, 0.7, 0.9):  # the 2% kept beyond each bound moves P10 and P90 by about 0.13 sd
        assert quantile(cdf, numeric, p) == pytest.approx(want[p], abs=0.16 * 8)


def test_open_tails_keep_at_least_the_floor_and_honour_larger_beliefs(numeric):
    cdf = cdf_from_percentiles(normal_percentiles(40, 5), numeric, below=0.0, above=0.0)
    assert cdf[0] == pytest.approx(0.02, abs=1e-6) and 1 - cdf[-1] == pytest.approx(0.02, abs=1e-6)
    cdf = cdf_from_percentiles(normal_percentiles(90, 20), numeric, below=0.0, above=0.31)
    ok(cdf, numeric)
    assert 1 - cdf[-1] == pytest.approx(0.31, abs=0.02)


def test_percentiles_beyond_an_open_bound_become_tail_mass(numeric):
    cdf = cdf_from_percentiles(normal_percentiles(100, 10), numeric)
    ok(cdf, numeric)
    assert 1 - cdf[-1] == pytest.approx(0.5, abs=0.05)


def test_everything_outside_the_range_is_still_valid(numeric):
    ok(cdf_from_percentiles(normal_percentiles(400, 10), numeric), numeric)
    ok(cdf_from_percentiles(normal_percentiles(-400, 10), numeric), numeric)


@pytest.mark.parametrize("floor", [0.001, 0.02])
def test_a_huge_tail_never_squeezes_the_other_tail_below_the_minimum(numeric, monkeypatch, floor):
    monkeypatch.setattr("forecast_bot.distributions.TAIL_FLOOR", floor)
    cdf = cdf_from_masses([1.0] * numeric.bins, numeric, below=0.0, above=0.999)
    ok(cdf, numeric)
    assert cdf[0] >= floor - 1e-9


def test_closed_bounds_are_exact(numeric):
    q = replace(numeric, open_lower=False, open_upper=False)
    cdf = cdf_from_percentiles(normal_percentiles(3, 5), q)
    ok(cdf, q)
    assert cdf[0] == 0.0 and cdf[-1] == 1.0


def test_a_spike_is_flattened_to_the_allowed_height(numeric):
    cdf = cdf_from_percentiles(dict.fromkeys(LEVELS, 50.0), numeric)
    ok(cdf, numeric)
    assert max(np.diff(cdf)) > 0.15, "a confident forecast should stay close to the cap, not be smeared out"


def test_percentiles_in_the_wrong_order_are_sorted_when_nearly_right_and_refused_when_not(numeric):
    good = normal_percentiles(40, 8)
    slightly = {**good, 0.4: good[0.5], 0.5: good[0.4]}
    ok(cdf_from_percentiles(slightly, numeric), numeric)
    with pytest.raises(InvalidForecast, match="increase"):
        cdf_from_percentiles({p: -v for p, v in good.items()}, numeric)


def test_a_log_axis_does_not_turn_a_near_miss_into_a_unit_mistake(numeric):
    q = replace(numeric, range_min=1.0, range_max=1000.0, zero_point=0.0, open_lower=False)
    ok(cdf_from_percentiles({0.1: 0.0, 0.5: 3.0, 0.9: 40.0}, q), q)


def test_a_unit_mistake_is_refused(numeric):
    q = replace(numeric, open_lower=False, open_upper=False)
    with pytest.raises(InvalidForecast, match="range"):
        cdf_from_percentiles(normal_percentiles(40_000_000, 8_000_000), q)


@pytest.mark.parametrize(
    "bad", [{0.5: 10.0}, {0.1: 1.0, 0.9: math.nan}, {0.1: 1.0, 0.5: math.inf}, {0.0: 1.0, 1.5: 3.0}, {}]
)
def test_unusable_percentiles_are_refused(bad, numeric):
    with pytest.raises(InvalidForecast):
        cdf_from_percentiles(bad, numeric)


def test_masses_land_in_their_own_bins(question):
    q = question("discrete")  # 0..7 strikes, open above
    cdf = cdf_from_masses([0.5, 0.2, 0.1, 0.1, 0.05, 0.03, 0.0, 0.0], q, below=0.0, above=0.02)
    ok(cdf, q)
    assert np.diff(cdf)[:3] == pytest.approx([0.5, 0.2, 0.1], abs=0.01)
    assert cdf[0] == 0.0 and 1 - cdf[-1] == pytest.approx(0.02, abs=0.005)


def test_masses_must_match_the_grid(question):
    with pytest.raises(InvalidForecast, match="8"):
        cdf_from_masses([1.0], question("discrete"))
    with pytest.raises(InvalidForecast):
        cdf_from_masses([0.0] * 8, question("discrete"))
    with pytest.raises(InvalidForecast):
        cdf_from_masses([-0.1] + [0.2] * 7, question("discrete"))


def test_log_scaled_axis(numeric):
    q = replace(numeric, range_min=1.0, range_max=10000.0, zero_point=0.0)
    want = {0.05: 10, 0.25: 60, 0.5: 200, 0.75: 700, 0.95: 4000}
    cdf = cdf_from_percentiles(want, q)
    ok(cdf, q)
    assert quantile(cdf, q, 0.5) == pytest.approx(200, rel=0.1)


def test_date_axis(question):
    q = question("date")
    lo, hi = q.range_min, q.range_max
    cdf = cdf_from_percentiles({p: lo + (hi - lo) * p for p in LEVELS}, q)
    ok(cdf, q)


def test_real_mantic_grids():
    for post in MANTIC:
        q = parse_post(post, "s")[0]
        if q.bins:
            mid, span = (q.range_min + q.range_max) / 2, q.range_max - q.range_min
            ok(cdf_from_percentiles(normal_percentiles(mid, span / 10), q), q)


def test_pool_is_the_pointwise_mean(numeric):
    a = cdf_from_percentiles(normal_percentiles(30, 3), numeric)
    b = cdf_from_percentiles(normal_percentiles(70, 3), numeric)
    pooled = pool_cdfs([a, b], numeric)
    ok(pooled, numeric)
    assert pooled == pytest.approx(((np.array(a) + np.array(b)) / 2).tolist(), abs=1e-6)


def test_a_lone_dissenter_keeps_its_share_of_the_pool(numeric):
    """A median would erase it; the mean keeps a third of its mass, which bounds the worst loss."""
    crowd = cdf_from_percentiles(normal_percentiles(30, 2), numeric)
    dissenter = cdf_from_percentiles(normal_percentiles(80, 2), numeric)
    pooled = pool_cdfs([crowd, crowd, dissenter], numeric)
    mass_near_80 = pooled[180] - pooled[140]
    assert mass_near_80 == pytest.approx((dissenter[180] - dissenter[140]) / 3, abs=0.02)


def test_pool_refuses_invalid_members(numeric):
    good = cdf_from_percentiles(normal_percentiles(30, 3), numeric)
    with pytest.raises(InvalidForecast):
        pool_cdfs([good, good[:-1]], numeric)
    with pytest.raises(InvalidForecast):
        pool_cdfs([], numeric)


# Property tests: hostile inputs on arbitrary axes ------------------------------------------------
axes = st.tuples(
    st.floats(-1e6, 1e6),
    st.floats(1e-3, 1e7),
    st.sampled_from([1, 2, 3, 5, 8, 12, 31, 39, 40, 41, 100, 200, 450, 2000]),
    st.booleans(),
    st.booleans(),
    st.booleans(),
)


def build_axis(q, axis):
    lo, span, bins, open_lower, open_upper, log = axis
    return replace(
        q,
        range_min=lo,
        range_max=lo + span,
        zero_point=lo - span / 50 if log else None,
        bins=bins,
        open_lower=open_lower,
        open_upper=open_upper,
    )


@settings(max_examples=400, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    axis=axes,
    raw=st.lists(st.floats(-0.24, 1.24), min_size=2, max_size=13),
    tails=st.tuples(st.floats(0, 1), st.floats(0, 1)),
)
def test_any_percentiles_on_any_axis_give_an_accepted_forecast(question, axis, raw, tails):
    q = build_axis(question("numeric"), axis)
    values = sorted(q.range_min + r * (q.range_max - q.range_min) for r in raw)
    levels = sorted(LEVELS[: len(values)])
    ok(cdf_from_percentiles(dict(zip(levels, values, strict=True)), q, below=tails[0], above=tails[1]), q)


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(axis=axes, seed=st.integers(0, 2**32 - 1), tails=st.tuples(st.floats(0, 1), st.floats(0, 1)))
def test_any_masses_on_any_axis_give_an_accepted_forecast(question, axis, seed, tails):
    q = build_axis(question("numeric"), axis)
    rng = np.random.default_rng(seed)
    masses = rng.exponential(size=q.bins) * (rng.random(q.bins) < 0.3)
    if masses.sum() == 0:
        masses[0] = 1.0
    ok(cdf_from_masses(masses.tolist(), q, below=tails[0], above=tails[1]), q)


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(axis=axes, centres=st.lists(st.floats(0, 1), min_size=1, max_size=7))
def test_pooling_accepted_forecasts_gives_an_accepted_forecast(question, axis, centres):
    q = build_axis(question("numeric"), axis)
    span = q.range_max - q.range_min
    members = [cdf_from_percentiles(normal_percentiles(q.range_min + c * span, span / 9), q) for c in centres]
    pooled = pool_cdfs(members, q)
    ok(pooled, q)
    # The reason for a mean: every bin and every tail keeps its share of what any one member gave it.
    mass = np.diff(np.array([*members, pooled]), axis=1, prepend=0, append=1)
    assert (mass[-1] >= mass[:-1].max(axis=0) / len(members) - 1e-9).all()
