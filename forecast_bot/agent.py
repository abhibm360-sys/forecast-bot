"""The research loop: the model decides what to look up, the bot does it, within hard limits.

Metaculus's own reference bots show why this exists: on the same 85 questions a small model scored
far better with a research loop than with a single prompt (README). The exchange is plain JSON text
rather than a provider's tool-calling feature, so a conversation can move to another model when a
quota runs out, and one request can carry several lookups.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import prompts
from .clock import Clock
from .llm import NoModelAvailable
from .parsing import ParseError, extract_json
from .questions import Question
from .tools import Source, ToolResult

FENCE = re.compile(r"<\s*/?\s*untrusted[^>]*>", re.I)


class ResearchFailed(Exception):
    """Nothing usable was found, so there is no basis for a forecast."""


@dataclass
class Research:
    question: Question
    model: str = ""
    messages: list[dict] = field(default_factory=list)
    entries: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)
    labels: dict[str, str] = field(default_factory=dict)
    sources: list[Source] = field(default_factory=list)
    turns: int = 0
    prefix: str = "S"  # keeps the source labels of two researchers apart

    def show(self, result: ToolResult) -> str:
        """A tool result as the models see it: fenced, with numbered sources."""
        names = []
        for s in result.sources:
            if s.url not in self.labels:
                self.labels[s.url] = f"{self.prefix}{len(self.labels) + 1}"
                self.sources.append(s)
            names.append(
                f"[{self.labels[s.url]}] {FENCE.sub('', s.title)[:120]} {s.url[:500]}".replace("  ", " ")
            )
        text = FENCE.sub("", result.text)
        shown = (
            f"RESULT OF {FENCE.sub('', result.label)}\n<untrusted>\n{text}\n"
            + ("Sources:\n" + "\n".join(names) + "\n" if names else "")
            + "</untrusted>"
        )
        self.entries.append(shown)
        return shown

    def transcript(self, limit: int = 60_000) -> str:
        """The whole research for the other forecasters, trimmed evenly if it is very long."""
        entries = self.entries
        total = sum(map(len, entries))
        if total > limit:
            share = limit / total
            entries = [
                e if len(e) < 1500 else e[: max(1200, int(len(e) * share))] + "\n[cut]\n</untrusted>"
                for e in entries
            ]
        parts = ["RESEARCH", *entries]
        if self.notes:
            parts.append("RESEARCHER'S NOTES\n" + "\n".join(f"- {n}" for n in self.notes))
        if self.findings:
            parts.append("RESEARCHER'S FINDINGS\n" + "\n".join(f"- {f}" for f in self.findings))
        return "\n\n".join(parts)

    def ask(self, text: str) -> list[dict]:
        """The conversation so far plus one more message from us."""
        if self.messages and self.messages[-1]["role"] == "user":
            return [*self.messages[:-1], {"role": "user", "text": f"{self.messages[-1]['text']}\n\n{text}"}]
        return [*self.messages, {"role": "user", "text": text}]


def _calls(data: dict, limit: int) -> list[tuple[str, dict]]:
    wanted = data.get("calls")
    if not isinstance(wanted, list):
        return []
    good = [c for c in wanted if isinstance(c, dict) and isinstance(c.get("tool"), str)]
    return [(c["tool"], c["args"] if isinstance(c.get("args"), dict) else {}) for c in good][:limit]


def investigate(
    question: Question,
    llm,
    box,
    *,
    turns: int,
    calls_per_turn: int = 5,
    deadline: float,
    clock: Clock | None = None,
    prefer: Iterable[str] = (),
    prefix: str = "S",
) -> Research:
    clock = clock or Clock()
    research = Research(question, prefix=prefix)
    opening = box.opening()
    usable = any(r.ok and r.sources for r in opening)
    system = prompts.researcher_system(box.specs(), turns, calls_per_turn)
    first = [
        question.as_text(),
        prompts.today_line(question, clock.now()),
        "These lookups were already done:",
        *(research.show(r) for r in opening),
    ]
    first.append(f"You have {turns} turns. Reply with one JSON object.")
    research.messages = [{"role": "user", "text": "\n\n".join(first)}]
    asked: set[str] = set()
    stumbles = 0

    def look_up(call: tuple[str, dict]) -> ToolResult:
        key = json.dumps(call, sort_keys=True, default=str)
        if key in asked:
            return ToolResult("already looked up, see above", ok=False, label=call[0])
        asked.add(key)
        return box.call(*call)

    for turn in range(1, turns + 1):
        if clock.time() >= deadline:
            break
        try:
            reply = llm.complete(
                "agent",
                system,
                research.messages,
                deadline=deadline,
                prefer=[research.model] if research.model else prefer,
            )
        except NoModelAvailable:
            if turn == 1:
                raise
            break
        research.turns, research.model = turn, reply.model
        research.messages.append({"role": "assistant", "text": reply.text})
        try:
            data = extract_json(reply.text)
            calls = _calls(data, calls_per_turn)
            if not calls and not data.get("done"):
                raise ParseError('give either "calls" with at least one tool, or "done": true')
        except ParseError as e:
            stumbles += 1
            if stumbles >= 2 or turn == turns:
                break
            research.messages.append(
                {"role": "user", "text": prompts.correction(f"it must be one JSON object; {e}")}
            )
            continue
        stumbles = 0
        if isinstance(data.get("notes"), str) and data["notes"].strip():
            research.notes.append(FENCE.sub("", data["notes"].strip())[:1500])
        if data.get("done"):
            found = data.get("findings")
            research.findings = (
                [FENCE.sub("", str(f))[:600] for f in found if isinstance(f, str)][:20]
                if isinstance(found, list)
                else []
            )
            break
        if turn == turns:
            break
        # Duplicates are settled in order first, the real lookups then run side by side.
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(look_up, calls))
        usable = usable or any(r.ok and r.sources for r in results)
        left = turns - turn
        ending = (
            'This is your last turn: finish with "done": true.'
            if left == 1
            else f"You have {left} turns left."
        )
        research.messages.append(
            {"role": "user", "text": "\n\n".join([*(research.show(r) for r in results), ending])}
        )
    if not usable:
        raise ResearchFailed("no source could be read")
    return research
