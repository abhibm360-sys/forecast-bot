"""Metaculus's scoring rules, after scoring/score_math.py and scoring/utils.py in
github.com/Metaculus/metaculus. The bot itself only needs `outcome_index`, for the weekly review.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from .questions import CONTINUOUS, Question


def outcome_index(resolution: str | None, q: Question) -> int | None:
    """Which entry of the forecast's probability list came true; None if nothing can be scored."""
    if resolution in (None, "", "annulled", "ambiguous"):
        return None
    if q.type == "binary":
        return {"no": 0, "yes": 1}.get(resolution)
    if q.type == "multiple_choice":
        return q.options.index(resolution) if resolution in q.options else None
    if resolution == "below_lower_bound":
        return 0
    if resolution == "above_upper_bound":
        return q.bins + 1
    if q.type == "date":
        from .questions import _time

        location = q.location(_time(resolution).timestamp())
    else:
        location = q.location(float(resolution))
    if location < 0:
        return 0
    if location > 1:
        return q.bins + 1
    return q.bins if location == 1 else max(int(location * q.bins + 1 - 1e-10), 1)


def baseline_score(pmf: Sequence[float], index: int, kind: str, open_bounds: int = 0) -> float:
    """100 for a perfect binary or multiple choice forecast, 0 for a uniform one."""
    p = pmf[index]
    if kind in CONTINUOUS:
        outside = index in (0, len(pmf) - 1)
        reference = 0.05 if outside else (1 - 0.05 * open_bounds) / (len(pmf) - 2)
        return 50 * math.log(p / reference)
    return 100 * math.log(p * len(pmf)) / math.log(len(pmf))


def peer_score(p: float, others: Sequence[float], kind: str) -> float:
    """How much better than the average rival, on the probability given to what happened."""
    mean_log = math.fsum(math.log(o) for o in others) / len(others)
    return 100 * (math.log(p) - mean_log) * (0.5 if kind in CONTINUOUS else 1.0)


def prize_share(scores: Mapping[str, float], pool: float, minimum: float = 50.0) -> dict[str, float]:
    """Prizes are proportional to the squared positive total; anything under the minimum is
    handed back to the pool (assign_prize_percentages_ on the platform)."""
    takes = {k: max(v, 0.0) ** 2 for k, v in scores.items()}
    remaining = sum(takes.values())
    kept: dict[str, float] = {}
    for name in sorted(takes, key=takes.get):
        if takes[name] <= 0 or takes[name] / remaining < minimum / pool:
            remaining -= takes[name]
        else:
            kept[name] = takes[name]
    total = sum(kept.values()) or 1.0
    return {k: pool * kept[k] / total if k in kept else 0 for k in scores}
