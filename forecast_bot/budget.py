"""Hard limits on model use: requests per minute, per day and per run, and never any money.

Google publishes that free quotas are per project and reset at midnight Pacific, but not how large
they are. So each model starts with a cautious assumption used only for planning; the real quota is
learned when the service refuses a request, and remembered for a week.
"""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

from .clock import Clock
from .state import State

PACIFIC = ZoneInfo("America/Los_Angeles")
LEARNED_DAYS = 7
DISCOVERY = 10  # extra requests to plan with while a model has not refused anything yet


@dataclass(frozen=True)
class Model:
    id: str
    provider: str
    roles: tuple[str, ...]
    rpm: int = 8
    daily: int = 20
    thinking: str = ""
    free: bool = True


@dataclass(frozen=True)
class Limits:
    max_usd: float = 0.0
    requests_per_run: int = 200
    requests_per_day: int = 600


class BudgetError(Exception):
    pass


class ModelExhausted(BudgetError):
    """This model cannot be used now; another one may be."""


class RunLimitReached(BudgetError):
    """No model may be used any more in this run or today."""


class CostGuard(BudgetError):
    """Something would cost, or has cost, money."""


def pacific_day(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, UTC).astimezone(PACIFIC).date().isoformat()


def share_of_day_left(timestamp: float) -> float:
    """How much of the quota day is still to come, from 1 just after midnight Pacific to 0."""
    now = datetime.fromtimestamp(timestamp, UTC).astimezone(PACIFIC)
    return 1 - (now.hour * 3600 + now.minute * 60 + now.second) / 86400


class Budget:
    def __init__(self, limits: Limits, state: State, clock: Clock):
        self.limits, self.state, self.clock = limits, state, clock
        self._lock = threading.RLock()
        self._recent: dict[str, deque[float]] = defaultdict(deque)
        self.used_this_run = 0

    # Bookkeeping ------------------------------------------------------------------------------
    def _today(self) -> dict:
        """Today's counters; closing a day turns yesterday's experience into tomorrow's plan."""
        day = pacific_day(self.clock.time())
        usage = self.state.data["usage"]
        if usage.get("day") != day:
            for name, entry in usage.get("models", {}).items():
                known = self.state.data["learned"].get(name, {}).get("quota", 0)
                if entry["out"] or entry["used"] > known:
                    self.state.data["learned"][name] = {
                        "quota": entry["used"],
                        "exact": entry["out"],
                        "day": usage["day"],
                    }
            usage.clear()
            usage.update(day=day, models={})
        return usage["models"]

    def _entry(self, model: Model) -> dict:
        return self._today().setdefault(model.id, {"used": 0, "out": False})

    def _quota(self, model: Model) -> tuple[int, bool]:
        known = self.state.data["learned"].get(model.id)
        if not known:
            return model.daily, False
        age = (date.fromisoformat(pacific_day(self.clock.time())) - date.fromisoformat(known["day"])).days
        if known["exact"] and age <= LEARNED_DAYS:
            return known["quota"], True
        return max(model.daily, known["quota"]), False

    # Questions --------------------------------------------------------------------------------
    def available(self, model: Model) -> bool:
        with self._lock:
            return not self._entry(model)["out"]

    def capacity(self, models: Iterable[Model]) -> int:
        """Requests that can still be planned today across these models."""
        with self._lock:
            total = 0
            for model in models:
                entry = self._entry(model)
                quota, exact = self._quota(model)
                if not entry["out"]:
                    left = quota - entry["used"]
                    total += max(left, 0 if exact or not entry["used"] else DISCOVERY)
            used_today = sum(e["used"] for e in self._today().values())
            return max(
                0,
                min(
                    total,
                    self.limits.requests_per_run - self.used_this_run,
                    self.limits.requests_per_day - used_today,
                ),
            )

    # Spending ---------------------------------------------------------------------------------
    def _refuse_cost(self, model: Model) -> None:
        spent = self.state.data["cost_usd"]
        if spent > self.limits.max_usd + 1e-9:
            raise CostGuard(
                f"a cost of ${spent:.4f} was reported against a limit of ${self.limits.max_usd:.2f}"
            )
        if not model.free and self.limits.max_usd <= 0:
            raise CostGuard(f"{model.id} is not free and max_usd is 0")

    def reserve(self, model: Model, deadline: float | None = None) -> None:
        """Count one request, waiting for the per-minute window if that still meets the deadline."""
        while True:
            with self._lock:
                self._refuse_cost(model)
                if self.used_this_run >= self.limits.requests_per_run:
                    raise RunLimitReached(
                        f"the limit of {self.limits.requests_per_run} requests per run is reached"
                    )
                if sum(e["used"] for e in self._today().values()) >= self.limits.requests_per_day:
                    raise RunLimitReached(
                        f"the limit of {self.limits.requests_per_day} requests per day is reached"
                    )
                entry = self._entry(model)
                if entry["out"]:
                    raise ModelExhausted(f"{model.id} has used up its free quota for today")
                now, recent = self.clock.time(), self._recent[model.id]
                while recent and now - recent[0] >= 60:
                    recent.popleft()
                if len(recent) < model.rpm:
                    recent.append(now)
                    entry["used"] += 1
                    self.used_this_run += 1
                    return
                wait = recent[0] + 60 - now
            if deadline is not None and now + wait > deadline:
                raise ModelExhausted(f"{model.id} would have to wait too long")
            self.clock.sleep(wait)

    def record(self, model: Model, cost_usd: float = 0.0) -> None:
        if cost_usd > 0:
            with self._lock:
                self.state.data["cost_usd"] = round(self.state.data["cost_usd"] + cost_usd, 6)
                self._refuse_cost(model)

    def mark_exhausted(self, model: Model, refused: int = 0) -> None:
        """The service said the daily quota is gone. `refused` requests did not count."""
        with self._lock:
            entry = self._entry(model)
            entry["out"] = True
            entry["used"] = max(0, entry["used"] - refused)
