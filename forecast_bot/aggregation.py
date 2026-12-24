"""Combine independent forecasts and keep the result away from the extremes.

Everything is a plain mean. A mean of k members gives every outcome at least 1/k of what any one
member gave it, so a single member that saw it coming limits the damage; a median can drop that
member altogether, which matters most when one of them did the research and the others only read it.
Reasons and sources are in README.md under "Why it is built this way".
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Limits:
    binary_low: float = 0.02
    binary_high: float = 0.98
    option_floor: float = 0.01


def pool_binary(members: Sequence[float], limits: Limits) -> float:
    if not members or any(not math.isfinite(p) or not 0 <= p <= 1 for p in members):
        raise ValueError("binary forecasts must be probabilities between 0 and 1")
    return min(max(math.fsum(members) / len(members), limits.binary_low), limits.binary_high)


def pool_options(
    members: Sequence[Mapping[str, float]], options: Sequence[str], limits: Limits
) -> dict[str, float]:
    if not members:
        raise ValueError("no forecasts to combine")
    for m in members:
        if set(m) != set(options):
            raise ValueError("every forecast must cover exactly the question's options")
        if any(not math.isfinite(v) or v < 0 for v in m.values()) or sum(m.values()) <= 0:
            raise ValueError("option probabilities must be zero or more")
    mean = {o: math.fsum(m[o] / math.fsum(m.values()) for m in members) / len(members) for o in options}
    # With many options the floor shrinks, so that it can never eat more than a tenth of the total.
    floor = max(min(limits.option_floor, 0.1 / len(options)), 0.00101)
    pinned: set[str] = set()
    while True:
        rest = math.fsum(v for o, v in mean.items() if o not in pinned)
        room = 1.0 - floor * len(pinned)
        pooled = {o: floor if o in pinned else v * room / rest for o, v in mean.items()}
        low = {o for o, v in pooled.items() if o not in pinned and v < floor}
        if not low:
            break
        pinned |= low
    top = max(pooled, key=pooled.get)
    pooled[top] = 1.0 - math.fsum(v for o, v in pooled.items() if o != top)
    return pooled
