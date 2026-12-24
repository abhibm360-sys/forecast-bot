"""A small on-disk cache, so that a retried question does not repeat its lookups."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path

from .clock import Clock


class Cache:
    def __init__(self, directory: Path, clock: Clock, ttl_seconds: float = 6 * 3600, max_entries: int = 400):
        self.directory, self.clock, self.ttl, self.max_entries = (
            Path(directory),
            clock,
            ttl_seconds,
            max_entries,
        )

    def _path(self, key: str) -> Path:
        return self.directory / (hashlib.sha256(key.encode()).hexdigest()[:32] + ".json")

    def get(self, key: str):
        try:
            entry = json.loads(self._path(key).read_text())
        except (OSError, ValueError):
            return None
        fresh = self.clock.time() - entry.get("time", 0) < self.ttl
        return entry.get("value") if fresh and entry.get("key") == key else None

    def put(self, key: str, value) -> None:
        with contextlib.suppress(OSError):  # a full disk must not stop a forecast
            self.directory.mkdir(parents=True, exist_ok=True)
            self._path(key).write_text(json.dumps({"key": key, "time": self.clock.time(), "value": value}))
            entries = sorted(self.directory.glob("*.json"), key=lambda p: p.stat().st_mtime)
            for old in entries[: -self.max_entries]:
                old.unlink(missing_ok=True)
