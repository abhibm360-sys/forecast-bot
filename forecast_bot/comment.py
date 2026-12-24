"""The private comment that goes with every forecast. Metaculus requires one for prizes and makes
bot comments public after the question closes."""

from __future__ import annotations

from collections.abc import Sequence

from .distributions import quantile
from .questions import Question

LIMIT = 7000  # Metaculus accepts private bot comments "within reasonable limits"


def describe(value, q: Question) -> str:
    """A forecast in words and numbers."""
    if q.type == "binary":
        return f"{value:.1%}"
    if q.type == "multiple_choice":
        return ", ".join(f"{o}: {p:.1%}" for o, p in value.items())
    points = ", ".join(
        f"P{int(p * 100)} {q.format_value(quantile(value, q, p))}" for p in (0.1, 0.25, 0.5, 0.75, 0.9)
    )
    if q.open_lower:
        points += f"; below the range {value[0]:.1%}"
    if q.open_upper:
        points += f"; above the range {1 - value[-1]:.1%}"
    return points


def build_comment(
    q: Question, value, members: Sequence, findings: Sequence[str], sources: Sequence, labels: dict[str, str]
) -> str:
    head = [
        "*Automated forecast: written and submitted by a bot, with no human in the loop.*",
        f"**Forecast{f' ({q.label})' if q.in_group and q.label else ''}:** {describe(value, q)}",
        f"**Method:** mean of {len(members)} independent forecasts by {len({m.model for m in members})} model(s), after agentic web research.",
    ]
    listing = "**Members:**\n" + "\n".join(
        f"- {m.model}{' (did the research)' if m.own_research else ''}"
        f"{' (calculated in Python)' if m.python else ''}: {describe(m.value, q)[:220]}"
        for m in members
    )
    tail = "**Sources:**\n" + "\n".join(
        f"- [{labels.get(s.url, '')}] {s.title[:90] or s.url[:90]}: {s.url[:220]}" for s in sources[:15]
    )
    parts = [*head, listing]
    if findings:
        parts.append("**Findings:**\n" + "\n".join(f"- {f[:400]}" for f in findings[:8]))
    room = LIMIT - sum(len(p) + 2 for p in parts) - len(tail) - 200
    reasoned = [m for m in members if m.rationale]
    for m, share in zip(reasoned, (0.65, 0.35), strict=False):
        size = max(int(room * share), 300)
        text = m.rationale if len(m.rationale) <= size else m.rationale[:size].rsplit(" ", 1)[0] + " [...]"
        parts.append(f"**Reasoning of {m.model}:** {text}")
    parts.append(tail)
    return "\n\n".join(parts)[:LIMIT]
