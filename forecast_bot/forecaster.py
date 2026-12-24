"""One question from start to finish: research, independent forecasts, one combined answer.

When something essential is missing the bot stays out. An unforecast question scores zero, while
small models without real research averaged below zero in Metaculus's own comparison (README).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import timedelta

from . import prompts
from .agent import Research, ResearchFailed, investigate
from .aggregation import Limits, pool_binary, pool_options
from .budget import share_of_day_left
from .clock import Clock
from .comment import build_comment, describe
from .distributions import pool_cdfs
from .llm import NoModelAvailable
from .parsing import ParseError, parse_forecast
from .questions import CONTINUOUS, Question
from .tools import Source


class Abstain(Exception):
    """No forecast this time. `quota` tells a shortage of free requests from a real failure."""

    def __init__(self, reason: str, quota: bool = False):
        super().__init__(reason)
        self.quota = quota


@dataclass(frozen=True)
class Plan:
    name: str
    agents: int  # independent researchers, each of which also forecasts
    turns: int  # model calls each researcher may use
    readers: int  # further forecasters who read all the research

    @property
    def cost(self) -> int:
        return self.agents * (self.turns + 1) + self.readers

    @property
    def members(self) -> int:
        return self.agents + self.readers


def choose_plan(plans: Sequence[Plan], capacity: int, waiting: int, expected: float = 0) -> Plan | None:
    """The richest plan the day's remaining requests allow, if every waiting question gets it and
    every question still expected today can at least get the cheapest one."""
    ordered = sorted(plans, key=lambda p: -p.cost)
    cheapest = ordered[-1]
    for plan in ordered:
        if plan.cost * max(waiting, 1) + cheapest.cost * expected <= capacity:
            return plan
    return cheapest if cheapest.cost <= capacity else None


@dataclass(frozen=True)
class Member:
    model: str
    value: float | dict | list
    rationale: str
    own_research: bool = False
    python: bool = False


@dataclass
class Outcome:
    value: float | dict | list
    payload: dict
    comment: str
    members: list[Member]
    plan: Plan
    sources: list[Source] = field(default_factory=list)

    def summary(self, q: Question) -> str:
        return describe(self.value, q)


class Forecaster:
    def __init__(
        self,
        llm,
        make_box: Callable[[Question], object],
        clock: Clock | None = None,
        *,
        plans: Sequence[Plan],
        limits: Limits | None = None,
        min_members: int = 3,
        minutes: float = 15,
        close_margin: float = 180,
        calls_per_turn: int = 5,
        expected_per_day: float = 0,
        python: bool = True,
        workers: int = 4,
    ):
        self.llm, self.make_box, self.clock = llm, make_box, clock or Clock()
        self.plans, self.limits, self.min_members = plans, limits or Limits(), min_members
        self.minutes, self.close_margin = minutes, close_margin
        self.calls_per_turn, self.expected_per_day, self.workers = calls_per_turn, expected_per_day, workers
        self.python = python

    def forecast(self, q: Question, waiting: int = 1) -> Outcome:
        """`waiting` counts the open questions still to do, this one included."""
        now = self.clock.time()
        last_moment = (q.close_time - timedelta(seconds=self.close_margin)).timestamp()
        if last_moment - now < 120:
            raise Abstain("it closes too soon")
        expected = self.expected_per_day * share_of_day_left(now)
        plan = choose_plan(self.plans, self.llm.capacity(), waiting, expected)
        if plan is None:
            raise Abstain("no free model quota left for a proper forecast", quota=True)
        deadline = min(now + self.minutes * 60, last_moment)
        studies = self._research(q, plan, now + 0.65 * (deadline - now), deadline)
        researchers = [m for _, m in studies if m]
        members = researchers + self._read(q, [r for r, _ in studies], plan, deadline)
        needed = min(self.min_members, plan.members - 1)
        if len(members) < needed:
            quota = self.llm.capacity() < min(p.cost for p in self.plans)
            raise Abstain(f"only {len(members)} of {plan.members} forecasts were usable", quota=quota)
        value = self._combine(q, [m.value for m in members])
        findings, sources, labels = self._evidence([r for r, _ in studies])
        comment = build_comment(q, value, members, findings, sources, labels)
        return Outcome(value, self._payload(q, value), comment, members, plan, sources)

    # Steps ------------------------------------------------------------------------------------
    def _research(
        self, q: Question, plan: Plan, research_deadline: float, deadline: float
    ) -> list[tuple[Research, Member | None]]:
        """Independent research runs. Each researcher forecasts at the end of its own conversation."""
        models = [m.id for m in self.llm.available("agent")]
        problems: list[Exception] = []

        def study(i: int) -> tuple[Research, Member | None] | None:
            prefer = models[i % len(models) :] + models[: i % len(models)] if models else []
            try:
                research = investigate(
                    q, self.llm, self.make_box(q), turns=plan.turns, calls_per_turn=self.calls_per_turn,
                    deadline=research_deadline, clock=self.clock, prefer=prefer, prefix="STUVWXYZ"[i % 8],
                )  # fmt: skip
            except (ResearchFailed, NoModelAvailable) as e:
                problems.append(e)
                return None
            system = prompts.researcher_system("(finished)", plan.turns, self.calls_per_turn)
            ask = research.ask(prompts.forecast_request(q, self.clock.now()))
            return research, self._one(
                q, "agent", system, ask, [research.model], deadline, own=True, python=True
            )

        with ThreadPoolExecutor(max_workers=min(self.workers, plan.agents)) as pool:
            studies = [s for s in pool.map(study, range(plan.agents)) if s]
        if not studies:
            quota = all(isinstance(p, NoModelAvailable) for p in problems)
            raise Abstain(f"research failed: {problems[0]}", quota=quota)
        return studies

    def _read(self, q: Question, studies: list[Research], plan: Plan, deadline: float) -> list[Member]:
        """Forecasts by models that read the full research but not each other's answers."""
        names = [m.id for m in self.llm.available("forecast")]
        did_research = {r.model for r in studies}
        names = [n for n in names if n not in did_research] + [n for n in names if n in did_research]
        if not names:
            return []
        material = "\n\n".join(r.transcript(60_000 // len(studies)) for r in studies)
        text = "\n\n".join([q.as_text(), material, prompts.forecast_request(q, self.clock.now())])

        def read(i: int) -> Member | None:
            return self._one(
                q,
                "forecast",
                prompts.FORECASTER,
                [{"role": "user", "text": text}],
                [names[i % len(names)]],
                deadline,
                python=i % 2 == 1,  # every other one, so that the pool never hangs on one method
            )

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return [m for m in pool.map(read, range(plan.readers)) if m]

    def _one(
        self,
        q: Question,
        role: str,
        system: str,
        messages: list[dict],
        prefer: list[str],
        deadline: float,
        own: bool = False,
        python: bool = False,
    ) -> Member | None:
        """One forecast, with one chance to correct an unusable answer. `python` lets the model
        calculate a distribution; it has no effect on questions that do not ask for one."""
        note = prompts.PYTHON if python and self.python and q.type in CONTINUOUS else ""
        for _ in range(2):
            try:
                reply = self.llm.complete(
                    role, system, messages, deadline=deadline, prefer=prefer, python=note
                )
            except NoModelAvailable:
                return None
            try:
                parsed = parse_forecast(reply.text, q)
            except ParseError as e:
                messages = [
                    *messages,
                    {"role": "assistant", "text": reply.text or "(empty)"},
                    {"role": "user", "text": prompts.correction(str(e))},
                ]
                prefer, note = [reply.model], ""
                continue
            return Member(reply.model, parsed.value, parsed.rationale, own, reply.python)
        return None

    def _combine(self, q: Question, values: list):
        if q.type == "binary":
            return pool_binary(values, self.limits)
        if q.type == "multiple_choice":
            return pool_options(values, q.options, self.limits)
        return pool_cdfs(values, q)

    @staticmethod
    def _payload(q: Question, value) -> dict:
        if q.type == "binary":
            return {"probability_yes": round(value, 6)}
        if q.type == "multiple_choice":
            return {"probability_yes_per_category": value}
        return {"continuous_cdf": value}

    @staticmethod
    def _evidence(studies: list[Research]) -> tuple[list[str], list[Source], dict[str, str]]:
        """Findings and sources for the comment, sources that a finding cites first."""
        labels: dict[str, str] = {}
        sources: list[Source] = []
        for research in studies:
            for source in research.sources:
                if source.url not in labels:
                    labels[source.url] = research.labels[source.url]
                    sources.append(source)
        findings = next((r.findings for r in studies if r.findings), [])
        text = " ".join(findings)
        sources.sort(key=lambda s: f"[{labels[s.url]}]" not in text)  # stable, so the order found is kept
        return findings, sources, labels
