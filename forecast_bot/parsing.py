"""Read a forecast out of a model's reply, or say exactly what is wrong with it."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime

from .distributions import InvalidForecast, cdf_from_masses, cdf_from_percentiles
from .questions import Question

SCALES = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "mn": 1e6,
    "million": 1e6,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
    "t": 1e12,
    "trillion": 1e12,
}
NUMBER = re.compile(r"^[^\d.+-]{0,3}([+-]?(?:\d[\d,_ ]*)?(?:\.\d+)?(?:e[+-]?\d+)?)\s*(%|[a-z]*)", re.I)


class ParseError(ValueError):
    """Written so that it can be shown to the model as a correction."""


@dataclass(frozen=True)
class Parsed:
    value: float | dict[str, float] | list[float]
    rationale: str = ""


def _objects(text: str):
    """Every top-level {...} in the text, ignoring braces inside strings."""
    depth, start, in_string, escaped = 0, None, False, False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"' and depth:
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                yield text[start : i + 1]


def _tidy(chunk: str) -> str:
    chunk = re.sub(r"^\s*//.*$", "", chunk, flags=re.M)
    return re.sub(r",(\s*[}\]])", r"\1", chunk)


def extract_json(text: str) -> dict:
    """The last JSON object in the text. Tolerates prose, code fences, comments, trailing commas."""
    found = None
    for chunk in _objects(text or ""):
        for candidate in (chunk, _tidy(chunk)):
            try:
                value = json.loads(candidate)
            except (json.JSONDecodeError, RecursionError):
                continue
            if isinstance(value, dict):
                found = value
            break
    if found is None:
        raise ParseError("no JSON object found; reply with one JSON object in the requested format")
    return found


def _number(raw, what: str) -> tuple[float, bool]:
    """A number and whether it was written as a percentage."""
    if isinstance(raw, bool) or raw is None:
        raise ParseError(f"{what} is missing or not a number")
    if isinstance(raw, (int, float)):
        return float(raw), False
    match = NUMBER.match(str(raw).strip().replace("\u2212", "-"))
    digits = re.sub(r"[,_ ]", "", match[1]) if match else ""
    if not re.search(r"\d", digits):
        raise ParseError(f"{what} is not a number: {str(raw)[:40]!r}")
    unit = match[2].lower()
    return float(digits) * SCALES.get(unit, 1.0), unit == "%"


def _probability(raw, what: str) -> float:
    value, percent = _number(raw, what)
    if percent:
        value /= 100
    elif value == 1:
        raise ParseError(f"{what} is 1, which could mean 1% or 100%; write 0.01 or 0.99")
    elif 1 < value <= 100:
        value /= 100
    if not 0 <= value <= 1:
        raise ParseError(f"{what} must be a probability between 0 and 1")
    return value


def _shares(raw: dict, what: str) -> dict:
    """Probabilities that should add up to 1 (or 100), rescaled to exactly 1."""
    values = {k: _number(v, f"{what} for {str(k)[:40]!r}")[0] for k, v in raw.items()}
    if any(v < 0 for v in values.values()):
        raise ParseError(f"{what} cannot be negative")
    total = sum(values.values())
    if not (0.9 <= total <= 1.1 or 90 <= total <= 110):
        raise ParseError(f"{what} add up to {total:g}; they must add up to 1")
    return {k: v / total for k, v in values.items()}


def _key(text) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().strip("\"'").casefold()


def _options(data: dict, q: Question) -> dict[str, float]:
    raw = data.get("probabilities")
    if not isinstance(raw, dict):
        raise ParseError('"probabilities" must be an object with one entry per option')
    given = {_key(k): v for k, v in raw.items()}
    wanted = {_key(o): o for o in q.options}
    if missing := [wanted[k] for k in wanted if k not in given]:
        raise ParseError(f"missing options: {', '.join(missing)[:200]}")
    if unknown := [k for k in given if k not in wanted]:
        raise ParseError(f"unknown options: {', '.join(unknown)[:200]}; use the option names exactly")
    return _shares({o: given[k] for k, o in wanted.items()}, "probabilities")


def _tails(data: dict, q: Question) -> tuple[float | None, float | None]:
    def read(name, is_open):
        return _probability(data[name], name) if is_open and data.get(name) is not None else None

    return read("probability_below_range", q.open_lower), read("probability_above_range", q.open_upper)


def _outcome_masses(data: dict, q: Question) -> list[float]:
    given = {}
    for k, v in data["probabilities"].items():
        given[round(_number(k, "outcome")[0], 6)] = v
    outcomes = [round(float(o), 6) for o in q.outcomes()]
    if missing := [f"{o:g}" for o in outcomes if o not in given]:
        raise ParseError(f"missing outcomes: {', '.join(missing)[:200]}; give one probability per outcome")
    if unknown := [f"{o:g}" for o in given if o not in outcomes]:
        raise ParseError(f"unknown outcomes: {', '.join(unknown)[:200]}")
    table = {o: given[o] for o in outcomes}
    for name, is_open in (
        ("probability_below_range", q.open_lower),
        ("probability_above_range", q.open_upper),
    ):
        table[name] = data.get(name, 0.0) if is_open and data.get(name) is not None else 0.0
    shares = _shares(table, "probabilities")
    below, above = shares.pop("probability_below_range"), shares.pop("probability_above_range")
    return cdf_from_masses([shares[o] for o in outcomes], q, below, above)


def _date(raw, what: str) -> float:
    try:
        moment = datetime.fromisoformat(str(raw).strip().replace("Z", "+00:00"))
    except ValueError as e:
        raise ParseError(f"{what} must be a date written as YYYY-MM-DD") from e
    return (moment if moment.tzinfo else moment.replace(tzinfo=UTC)).timestamp()


def _percentile_cdf(data: dict, q: Question) -> list[float]:
    raw = data.get("percentiles")
    if not isinstance(raw, dict) or len(raw) < 3:
        raise ParseError(
            '"percentiles" must be an object with at least three percentile levels, such as {"10": ..., "50": ..., "90": ...}'
        )
    points = {}
    for k, v in raw.items():
        level = _number(re.sub(r"[^\d.]", "", str(k)) or "x", "percentile level")[0]
        points[level] = _date(v, f"percentile {k}") if q.type == "date" else _number(v, f"percentile {k}")[0]
    if max(points) > 1:
        points = {level / 100: v for level, v in points.items()}
    return cdf_from_percentiles(points, q, *_tails(data, q))


def parse_forecast(text: str, q: Question) -> Parsed:
    data = extract_json(text)
    rationale = data.get("rationale")
    rationale = rationale.strip() if isinstance(rationale, str) else ""
    try:
        if q.type == "binary":
            if "probability" not in data:
                raise ParseError('the JSON object needs a "probability" field')
            return Parsed(_probability(data["probability"], '"probability"'), rationale)
        if q.type == "multiple_choice":
            return Parsed(_options(data, q), rationale)
        if q.per_outcome and isinstance(data.get("probabilities"), dict):
            return Parsed(_outcome_masses(data, q), rationale)
        return Parsed(_percentile_cdf(data, q), rationale)
    except InvalidForecast as e:
        raise ParseError(str(e)) from e
