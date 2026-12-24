"""Turn Metaculus API posts into plain Question objects.

The axis formulas follow the platform (github.com/Metaculus/metaculus, utils/the_math/formulas.py).
Nothing about the community prediction is kept: tournament rules forbid copying it, and leaving it
out here means no later step can leak it to a model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime

DEFAULT_BINS = 200
PER_OUTCOME_MAX_BINS = 30  # small discrete questions are asked outcome by outcome
TYPES = {"binary", "multiple_choice", "numeric", "discrete", "date"}
CONTINUOUS = {"numeric", "discrete", "date"}


class SkippedPost(Exception):
    """This post cannot be forecast; the message says why."""


@dataclass(frozen=True)
class Question:
    post_id: int
    question_id: int
    type: str
    title: str
    description: str
    resolution_criteria: str
    fine_print: str
    status: str
    open_time: datetime | None
    close_time: datetime
    resolve_time: datetime | None
    tournament: str
    url: str
    already_forecast: bool = False
    options: tuple[str, ...] = ()
    unit: str = ""
    label: str = ""
    in_group: bool = False
    range_min: float | None = None
    range_max: float | None = None
    zero_point: float | None = None
    open_lower: bool = False
    open_upper: bool = False
    bins: int | None = None
    weight: float = 1.0
    multi_resolution: bool = False
    resolution: str | None = None

    # The axis ---------------------------------------------------------------------------------
    def location(self, value: float) -> float:
        """Position on the question's axis: 0 at range_min, 1 at range_max, outside beyond them."""
        lo, hi = self.range_min, self.range_max
        if self.zero_point is None:
            return (value - lo) / (hi - lo)
        ratio = (hi - self.zero_point) / (lo - self.zero_point)
        inside = (value - lo) * (ratio - 1) + (hi - lo)
        inside = max(inside, (hi - lo) * 1e-9)  # at or beyond the zero point the log is undefined
        return (math.log(inside) - math.log(hi - lo)) / math.log(ratio)

    def value_at(self, location: float) -> float:
        lo, hi = self.range_min, self.range_max
        if self.zero_point is None:
            return lo + (hi - lo) * location
        ratio = (hi - self.zero_point) / (lo - self.zero_point)
        return lo + (hi - lo) * (ratio**location - 1) / (ratio - 1)

    def grid(self) -> list[float]:
        """The values at which the submitted CDF is read, bins + 1 of them."""
        return [self.value_at(i / self.bins) for i in range(self.bins + 1)]

    def outcomes(self) -> list[float]:
        """Centre of each bin; for a discrete question these are the possible answers."""
        centres = (self.value_at((i + 0.5) / self.bins) for i in range(self.bins))
        return [round(c) if abs(c - round(c)) < 1e-6 else round(c, 8) for c in centres]

    @property
    def per_outcome(self) -> bool:
        return self.type == "discrete" and self.bins <= PER_OUTCOME_MAX_BINS

    # Text -------------------------------------------------------------------------------------
    def format_value(self, value: float) -> str:
        if self.type == "date":
            return datetime.fromtimestamp(value, UTC).strftime("%Y-%m-%d")
        if value == int(value) and abs(value) < 1e15:
            return f"{int(value):,}"
        return f"{value:,.6g}" if abs(value) >= 1e-3 else f"{value:.3e}"

    def as_text(self) -> str:
        """Everything a model is told about the question."""

        def day(t: datetime | None) -> str:
            return t.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC") if t else "unknown"

        parts = [f"QUESTION: {self.title}"]
        if self.label and self.label not in self.title:
            parts.append(f"This is the part of the question labelled: {self.label}")
        parts += [
            f"Type: {self.type}",
            f"Opened: {day(self.open_time)}. Closes: {day(self.close_time)}. Expected to resolve: {day(self.resolve_time)}.",
            f"RESOLUTION CRITERIA:\n{self.resolution_criteria or '(none given)'}",
        ]
        if self.fine_print:
            parts.append(f"FINE PRINT:\n{self.fine_print}")
        if self.description:
            parts.append(f"BACKGROUND:\n{self.description[:6000]}")
        if self.options:
            parts.append("OPTIONS:\n" + "\n".join(f"- {o}" for o in self.options))
        if self.type in CONTINUOUS:
            parts.append(self._range_text())
        return "\n\n".join(parts)

    def _range_text(self) -> str:
        lo, hi = self.format_value(self.range_min), self.format_value(self.range_max)
        if self.type == "discrete":
            outcomes = self.outcomes()
            lo, hi = self.format_value(outcomes[0]), self.format_value(outcomes[-1])
        lines = [f"RANGE SHOWN ON THE QUESTION: {lo} to {hi}{f' {self.unit}' if self.unit else ''}."]
        below = (
            f"Outcomes below {lo} are possible." if self.open_lower else f"The outcome cannot be below {lo}."
        )
        above = (
            f"Outcomes above {hi} are possible." if self.open_upper else f"The outcome cannot be above {hi}."
        )
        lines += [below, above]
        if self.multi_resolution:
            lines.append("One distribution is scored against several outcomes, so describe their mixture.")
        return "\n".join(lines)


def _time(value) -> datetime | None:
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, UTC)
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _has_forecast(raw: dict) -> bool:
    mine = raw.get("my_forecasts") or {}
    return bool(mine.get("latest")) or bool(mine.get("history"))


def _parse(raw: dict, post: dict, tournament: str, site: str, shared: dict | None) -> Question:
    kind = raw.get("type")
    if kind == "quantitative":  # Mantic's name for numeric questions on any grid
        kind = "numeric"
    if kind not in TYPES:
        raise SkippedPost(f"unsupported question type {kind!r}")
    text = shared or raw
    scaling = raw.get("scaling") or {}

    def pick(name):
        return raw[name] if raw.get(name) is not None else scaling.get(name)

    axis = {}
    if kind in CONTINUOUS:
        if scaling.get("range_min") is None or scaling.get("range_max") is None:
            raise SkippedPost("continuous question without a range")
        zero = scaling.get("zero_point")
        axis = {
            "range_min": float(scaling["range_min"]),
            "range_max": float(scaling["range_max"]),
            "zero_point": None if zero is None else float(zero),
            "open_lower": bool(pick("open_lower_bound")),
            "open_upper": bool(pick("open_upper_bound")),
            "bins": int(pick("inbound_outcome_count") or DEFAULT_BINS),
        }
    options = tuple(raw.get("options") or ()) if kind == "multiple_choice" else ()
    if kind == "multiple_choice" and len(options) < 2:
        raise SkippedPost("multiple choice question without options")
    close = _time(raw.get("actual_close_time")) or _time(raw.get("scheduled_close_time"))
    if close is None:
        raise SkippedPost("question without a closing time")
    scheduled = _time(raw.get("scheduled_close_time"))
    return Question(
        post_id=int(post["id"]),
        question_id=int(raw["id"]),
        type=kind,
        title=raw["title"],
        description=text.get("description") or "",
        resolution_criteria=text.get("resolution_criteria") or "",
        fine_print=text.get("fine_print") or "",
        status=raw.get("status") or "",
        open_time=_time(raw.get("open_time")),
        close_time=min(close, scheduled) if scheduled else close,
        resolve_time=_time(raw.get("scheduled_resolve_time")),
        tournament=tournament,
        url=f"{site}/questions/{post['id']}/",
        already_forecast=_has_forecast(raw),
        options=options,
        unit=raw.get("unit") or "",
        label=raw.get("label") or "",
        in_group=shared is not None,
        weight=float(raw.get("question_weight") or 1.0),
        multi_resolution=raw.get("multi_resolution") is True,
        resolution=raw.get("resolution") or None,
        **axis,
    )


def parse_post(post: dict, tournament: str, site: str = "https://www.metaculus.com") -> list[Question]:
    """One post gives one question, or several when it is a group."""
    if group := post.get("group_of_questions"):
        shared = {k: group.get(k) for k in ("description", "resolution_criteria", "fine_print")}
        return [_parse(raw, post, tournament, site, shared) for raw in group.get("questions") or []]
    if post.get("conditional"):
        raise SkippedPost("unsupported: conditional question")
    if "notebook" in post:
        raise SkippedPost("unsupported: notebook, not a question")
    if not post.get("question"):
        raise SkippedPost("no question in this post")
    try:
        return [_parse(post["question"], post, tournament, site, None)]
    except (KeyError, TypeError, ValueError) as e:
        raise SkippedPost(f"unreadable post ({type(e).__name__}: {e})") from e
