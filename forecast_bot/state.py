"""What survives between runs: quota use, learned quotas and the submission ledger.

GitHub Actions restores and saves this directory through its cache. It never holds a forecast for
an open question, because the repository may be public.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows: no lock, which only matters for two manual runs at once
    fcntl = None


class State:
    def __init__(self, path: Path | None):
        self.path = Path(path) if path else None
        self.data: dict = {"usage": {}, "learned": {}, "cost_usd": 0.0, "questions": {}, "problems": {}}
        if self.path and self.path.exists():
            try:
                loaded = json.loads(self.path.read_text())
                self.data.update(
                    {k: v for k, v in loaded.items() if k in self.data and type(v) is type(self.data[k])}
                )
            except (json.JSONDecodeError, OSError, AttributeError):
                self.path.replace(self.path.with_name(self.path.name + ".damaged"))

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=self.path.parent, prefix=".state-")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(self.data, f, indent=1, sort_keys=True)
            os.replace(temporary, self.path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temporary)
            raise


class AlreadyRunning(Exception):
    pass


class RunLock:
    """One run at a time per state directory. The lock dies with the process."""

    def __init__(self, directory: Path):
        self.path = Path(directory) / "run.lock"

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("w")
        if fcntl:
            try:
                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as e:
                self.file.close()
                raise AlreadyRunning from e
        return self

    def __exit__(self, *_):
        self.file.close()
