"""Time, behind a small interface so that tests never really wait."""

from __future__ import annotations

import time
from datetime import UTC, datetime


class Clock:
    def time(self) -> float:
        return time.time()

    def now(self) -> datetime:
        return datetime.now(UTC)

    def sleep(self, seconds: float) -> None:
        time.sleep(max(0.0, seconds))
