"""Build distributions that Metaculus accepts.

A continuous forecast is a CDF read at bins + 1 points. The server (questions/serializers/common.py
in github.com/Metaculus/metaculus) demands a minimum and a maximum step between points and exact
end points. `_finish` guarantees all of it by construction, and `cdf_errors` checks again before
anything is sent.

The idea of standardising a CDF this way comes from the official template (MIT License, Copyright
(c) 2024 Metaculus). Differences: a 2% floor beyond each open bound instead of 0.1%, tails that
decay instead of stopping, and an over-tall peak spills into its neighbours instead of being spread
over the whole range.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from .questions import DEFAULT_BINS, Question

TAIL_FLOOR = 0.02  # least mass beyond an open bound; see README "Why it is built this way"
MIN_INSIDE = 0.03  # least mass inside the range, so that every step can meet the server's minimum


class InvalidForecast(ValueError):
    """The numbers cannot be turned into a forecast; the message is written for the model."""


def cdf_errors(cdf: Sequence[float], q: Question) -> list[str]:
    """What the server would object to. Empty means acceptable."""
    if len(cdf) != q.bins + 1:
        return [f"needs {q.bins + 1} points, has {len(cdf)}"]
    values = np.round(np.asarray(cdf, float), 10)
    if not np.isfinite(values).all():
        return ["contains a value that is not a number"]
    steps, errors = np.round(np.diff(values), 9), []
    if (steps < round(0.01 / q.bins, 9)).any():
        errors.append("rises too slowly somewhere")
    if (steps > 0.2 * DEFAULT_BINS / q.bins).any():
        errors.append("rises too fast somewhere")
    if (values[0] < 0.001) if q.open_lower else (values[0] != 0.0):
        errors.append("wrong value at the lower bound")
    if (values[-1] > 0.999) if q.open_upper else (values[-1] != 1.0):
        errors.append("wrong value at the upper bound")
    return errors


def _spill_over_cap(steps: np.ndarray, cap: float) -> np.ndarray:
    """Cut bins to the cap and give the excess to the nearest bins that have room."""
    steps = steps.copy()
    n = len(steps)
    for i in np.argsort(-steps):
        excess = steps[i] - cap
        if excess <= 0:
            break
        steps[i] = cap
        for distance in range(1, n):
            sides = [j for j in (i - distance, i + distance) if 0 <= j < n]
            for k, j in enumerate(sides):
                gift = min(max(cap - steps[j], 0.0), excess / (len(sides) - k))
                steps[j] += gift
                excess -= gift
            if excess <= 1e-15:
                break
    return steps


def _finish(below: float, inner: Sequence[float], above: float, q: Question) -> list[float]:
    """Mass below, per bin and above the range -> an acceptable CDF."""
    n = q.bins
    least_below, least_above = TAIL_FLOOR if q.open_lower else 0.0, TAIL_FLOOR if q.open_upper else 0.0
    extra_below = max(below - least_below, 0.0) if q.open_lower else 0.0
    extra_above = max(above - least_above, 0.0) if q.open_upper else 0.0
    room = 1 - MIN_INSIDE - least_below - least_above
    if extra_below + extra_above > room:  # shrink what lies above the floors, never the floors
        shrink = room / (extra_below + extra_above)
        extra_below, extra_above = extra_below * shrink, extra_above * shrink
    below, above = least_below + extra_below, least_above + extra_above
    inside = 1.0 - below - above
    weights = np.clip(np.asarray(inner, float), 0, None)
    total = weights.sum()
    weights = weights / total if total > 0 else np.full(n, 1 / n)
    least = 0.0105 / n  # the server's minimum step plus a 5% margin
    steps = (inside - n * least) * weights + least
    steps = _spill_over_cap(steps, 0.95 * 0.2 * DEFAULT_BINS / n)
    cdf = below + np.concatenate([[0.0], np.cumsum(steps)])
    cdf[-1] = 1.0 - above
    cdf = np.round(cdf, 10).tolist()
    if errors := cdf_errors(cdf, q):
        raise InvalidForecast("could not build an acceptable distribution: " + "; ".join(errors))
    return cdf


def _monotone_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fritsch-Carlson slopes: the cubic through the points never overshoots or turns back."""
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    if len(x) == 2:
        return np.array([d[0], d[0]])
    m = np.zeros(len(x))
    both = d[:-1] * d[1:] > 0
    w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        m[1:-1] = np.where(both, (w1 + w2) / (w1 / d[:-1] + w2 / d[1:]), 0.0)
    m[0], m[-1] = d[0], d[-1]
    return np.nan_to_num(m)


def _cdf_function(x: np.ndarray, p: np.ndarray, min_width: float):
    """Smooth CDF through (x, p), with exponential tails that keep the density continuous."""
    slopes = _monotone_slopes(x, p)
    left = max(p[0] * (x[1] - x[0]) / (p[1] - p[0]), min_width)
    right = max((1 - p[-1]) * (x[-1] - x[-2]) / (p[-1] - p[-2]), min_width)

    def f(at: np.ndarray) -> np.ndarray:
        i = np.clip(np.searchsorted(x, at, side="right") - 1, 0, len(x) - 2)
        h = x[i + 1] - x[i]
        t = np.clip((at - x[i]) / h, 0, 1)
        inner = (
            (1 + 2 * t) * (1 - t) ** 2 * p[i]
            + t * (1 - t) ** 2 * h * slopes[i]
            + t**2 * (3 - 2 * t) * p[i + 1]
            + t**2 * (t - 1) * h * slopes[i + 1]
        )
        low = p[0] * np.exp(np.minimum((at - x[0]) / left, 0))
        high = 1 - (1 - p[-1]) * np.exp(np.minimum((x[-1] - at) / right, 0))
        return np.where(at < x[0], low, np.where(at > x[-1], high, inner))

    return f


def _blend_tail(stated: float | None, implied: float) -> float:
    """Trust a stated out-of-range probability unless it contradicts the percentiles."""
    if stated is None:
        return implied
    stated = min(max(stated, 0.0), 1.0)
    return stated if abs(stated - implied) <= 0.10 else (stated + implied) / 2


def cdf_from_percentiles(
    percentiles: Mapping[float, float], q: Question, below: float | None = None, above: float | None = None
) -> list[float]:
    """Percentiles as {level in (0, 1): value}, plus optional stated chances beyond each bound."""
    points = sorted(percentiles.items())
    if len(points) < 2:
        raise InvalidForecast("give at least two percentiles, better nine or more")
    levels = np.array([a for a, _ in points], float)
    values = np.array([b for _, b in points], float)
    if not (np.isfinite(levels).all() and np.isfinite(values).all()) or levels[0] <= 0 or levels[-1] >= 1:
        raise InvalidForecast(
            "percentile levels must lie between 0 and 100 and every value must be a finite number"
        )
    inversions = int((np.diff(values) < 0).sum())
    if inversions > (len(values) - 1) / 3:
        raise InvalidForecast("percentile values must increase with the percentile level")
    values = np.sort(values)
    # Compared in plain units, not axis positions: a log axis stretches small misses into huge ones.
    relative = (values - q.range_min) / (q.range_max - q.range_min)
    middle = float(np.interp(0.5, levels, relative))
    too_low, too_high = middle < -0.25 or relative[0] < -2, middle > 1.25 or relative[-1] > 3
    if (too_low and not q.open_lower) or (too_high and not q.open_upper):
        raise InvalidForecast(
            f"the values are far outside the possible range {q.format_value(q.range_min)} to "
            f"{q.format_value(q.range_max)}{' ' + q.unit if q.unit else ''}; check the units"
        )
    x = np.clip([q.location(v) for v in values], -50, 50)
    gap = 1e-7
    x = np.maximum.accumulate(x + gap * np.arange(len(x)))  # equal values become a very steep rise
    f = _cdf_function(x, levels, min_width=0.25 / q.bins)
    at_grid = np.maximum.accumulate(np.clip(f(np.linspace(0, 1, q.bins + 1)), 0, 1))
    low = _blend_tail(below, float(at_grid[0]))
    high = _blend_tail(above, float(1 - at_grid[-1]))
    return _finish(low, np.diff(at_grid), high, q)


def cdf_from_masses(
    masses: Sequence[float], q: Question, below: float = 0.0, above: float = 0.0
) -> list[float]:
    """One probability per bin, in order."""
    values = np.asarray(masses, float)
    if len(values) != q.bins:
        raise InvalidForecast(f"needs one probability for each of the {q.bins} outcomes, got {len(values)}")
    if not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
        raise InvalidForecast("probabilities must be zero or more and cannot all be zero")
    return _finish(below, values, above, q)


def pool_cdfs(members: Sequence[Sequence[float]], q: Question) -> list[float]:
    """Pointwise mean: an equal mixture, which keeps some mass wherever any member put it.

    Every server rule is linear, so the mean of acceptable CDFs is acceptable too.
    """
    if not members:
        raise InvalidForecast("no distributions to combine")
    for m in members:
        if errors := cdf_errors(m, q):
            raise InvalidForecast("a member is not acceptable: " + "; ".join(errors))
    pooled = np.round(np.mean(np.asarray(members, float), axis=0), 10).tolist()
    if errors := cdf_errors(pooled, q):
        raise InvalidForecast("; ".join(errors))
    return pooled


def quantile(cdf: Sequence[float], q: Question, p: float) -> float:
    """The value below which a share p of the forecast lies (held at the range ends)."""
    location = float(np.interp(p, cdf, np.linspace(0, 1, len(cdf))))
    return q.value_at(location) if math.isfinite(location) else q.range_min
