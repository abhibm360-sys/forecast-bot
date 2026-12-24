"""The acceptance rules of the real Metaculus server, re-implemented for the fake server.

Ported from github.com/Metaculus/metaculus, questions/serializers/common.py, class
ForecastWriteSerializer (BSD 2-Clause License, Copyright (c) 2024, Metaculus), commit 73b4f07.
Kept separate from the bot's own code on purpose: the bot must satisfy an independent copy of
the rules, not its own idea of them.
"""

from __future__ import annotations

import numpy as np

DEFAULT_BINS = 200


def binary_errors(p) -> list[str]:
    if p is None:
        return ["probability_yes is required"]
    if not 0.001 <= float(p) <= 0.999:
        return ["probability_yes should be between 0.001 and 0.999 (inclusive)"]
    return []


def multiple_choice_errors(probs, options) -> list[str]:
    if not isinstance(probs, dict):
        return ["Forecast must be a dictionary"]
    if set(options) - set(probs):
        return [f"Forecast must reflect current options: {options}"]
    if set(probs) - set(options):
        return ["Forecast contains probabilities for unknown options"]
    errors = [
        "Probabilities for current options must be between 0.001 and 0.999"
        for v in probs.values()
        if v is None or not 0.001 <= v <= 0.999
    ]
    if not np.isclose(sum(v for v in probs.values() if v), 1):
        errors.append("Forecast values must sum to 1.0")
    return errors


def continuous_errors(cdf, bins, open_lower, open_upper) -> list[str]:
    if not cdf:
        return ["continuous_cdf is required for continuous questions"]
    errors = []
    bins = bins or DEFAULT_BINS
    cdf = np.round(cdf, 10).tolist()
    steps = np.round([b - a for a, b in zip(cdf, cdf[1:], strict=False)], 9)
    if len(cdf) != bins + 1:
        errors.append(f"continuous_cdf must have {bins + 1} values")
    min_diff = np.round(0.01 / bins, 9)
    if not all(steps >= min_diff):
        errors.append(f"continuous_cdf must be increasing by at least {min_diff} at every step")
    max_diff = 0.2 * DEFAULT_BINS / bins
    if not all(steps <= max_diff):
        errors.append(f"continuous_cdf must be increasing by no more than {max_diff} at every step")
    if open_lower:
        if not cdf[0] >= 0.001:
            errors.append("continuous_cdf at lower bound must be at least 0.001")
    elif cdf[0] != 0.0:
        errors.append("continuous_cdf[0] must be 0.0 for a closed lower bound")
    if open_upper:
        if not cdf[-1] <= 0.999:
            errors.append("continuous_cdf at upper bound must be at most 0.999")
    elif cdf[-1] != 1.0:
        errors.append("continuous_cdf at upper bound must be 1.00")
    return errors


def forecast_errors(question: dict, forecast: dict) -> list[str]:
    """Errors the server would return for one entry of the forecasts list."""
    kind = question["type"]
    p, mc, cdf = (
        forecast.get(k) for k in ("probability_yes", "probability_yes_per_category", "continuous_cdf")
    )
    if kind == "binary":
        return (
            ["Only probability_yes should be provided for binary questions"]
            if mc or cdf
            else binary_errors(p)
        )
    if kind == "multiple_choice":
        if p or cdf:
            return ["Only probability_yes_per_category should be provided for multiple choice questions"]
        return multiple_choice_errors(mc, question["options"])
    if p or mc:
        return ["Only continuous_cdf should be provided for continuous questions"]
    scaling = question.get("scaling") or {}
    bins = question.get("inbound_outcome_count") or scaling.get("inbound_outcome_count")
    return continuous_errors(cdf, bins, question.get("open_lower_bound"), question.get("open_upper_bound"))
