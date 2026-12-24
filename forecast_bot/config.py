"""Settings from config.toml, secrets from the environment only."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path

from .aggregation import Limits as ForecastLimits
from .budget import Limits, Model
from .forecaster import Plan

ROOT = Path(__file__).resolve().parent.parent
KEYS = {
    "METACULUS_TOKEN": "metaculus",
    "MANTIC_TOKEN": "mantic",
    "GEMINI_API_KEY": "gemini",
    "OPENROUTER_API_KEY": "openrouter",
    "KEENABLE_API_KEY": "keenable",
    "ASKNEWS_API_KEY": "asknews",
}
PLACEHOLDERS = {"REPLACE_ME", "your-token-here", "your-api-key-here", "changeme"}
ROLES = {"agent", "forecast", "search"}
PLATFORMS = {"metaculus": "https://www.metaculus.com/api", "mantic": "https://competitions.mantic.com/api"}


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Tournament:
    slug: str
    priority: int = 1
    platform: str = "metaculus"
    enabled: bool = True
    project_id: int | None = None  # looked up instead of the slug when known: it never changes

    @property
    def key(self) -> str:
        return str(self.project_id or self.slug)


@dataclass(frozen=True)
class ForecastSettings:
    min_members: int = 3
    minutes_per_question: float = 15
    calls_per_turn: int = 5
    binary_low: float = 0.02
    binary_high: float = 0.98
    option_floor: float = 0.01
    max_attempts: int = 3
    retry_minutes: float = 25
    max_run_minutes: float = 50
    expected_per_day: float = 8
    python: bool = True

    @property
    def pool_limits(self) -> ForecastLimits:
        return ForecastLimits(self.binary_low, self.binary_high, self.option_floor)


@dataclass(frozen=True)
class Config:
    tournaments: tuple[Tournament, ...]
    models: tuple[Model, ...]
    plans: tuple[Plan, ...]
    limits: Limits
    forecast: ForecastSettings
    test_tournament: str
    keys: dict[str, str] = field(default_factory=dict, repr=False)
    endpoints: dict[str, str] = field(default_factory=dict)
    state_dir: Path = ROOT / "state"
    record_dir: Path = ROOT / "track_record"

    def base_url(self, platform: str) -> str:
        return self.endpoints.get(platform, PLATFORMS[platform])


def _build(cls, raw: Mapping, where: str):
    """A dataclass from a table, refusing unknown names and wrong types."""
    known = {f.name: f for f in fields(cls)}
    if unknown := set(raw) - set(known):
        raise ConfigError(f"{where}: unknown setting {', '.join(sorted(unknown))}")
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()}
    try:
        return cls(**values)
    except TypeError as e:
        raise ConfigError(f"{where}: {e}") from e


def _need(ok: bool, message: str) -> None:
    if not ok:
        raise ConfigError(message)


def load_config(path: Path | None = None, env: Mapping[str, str] | None = None) -> Config:
    path = Path(path or ROOT / "config.toml")
    env = os.environ if env is None else env
    try:
        raw = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"cannot read {path.name}: {e}") from e
    sections = {"test_tournament", "forecast", "limits", "tournaments", "plans", "models"}
    if unknown := set(raw) - sections:
        raise ConfigError(f"unknown setting {', '.join(sorted(unknown))}")
    config = Config(
        tournaments=tuple(_build(Tournament, t, "tournaments") for t in raw.get("tournaments", [])),
        models=tuple(_build(Model, m, "models") for m in raw.get("models", [])),
        plans=tuple(_build(Plan, p, "plans") for p in raw.get("plans", [])),
        limits=_build(Limits, raw.get("limits", {}), "limits"),
        forecast=_build(ForecastSettings, raw.get("forecast", {}), "forecast"),
        test_tournament=raw.get("test_tournament", "bot-testing-area"),
        keys={
            name: value.strip()
            for var, name in KEYS.items()
            if (value := env.get(var) or "").strip() and value.strip() not in PLACEHOLDERS
        },
    )
    f, limits = config.forecast, config.limits
    _need(limits.max_usd >= 0, "limits: max_usd cannot be negative")
    _need(
        limits.requests_per_run > 0 and limits.requests_per_day > 0,
        "limits: requests_per_run and requests_per_day must be positive",
    )
    _need(f.min_members >= 1, "forecast: min_members must be at least 1")
    _need(
        0.001 <= f.binary_low < 0.5 < f.binary_high <= 0.999,
        "forecast: binary_low and binary_high must lie within 0.001 and 0.999",
    )
    _need(0.001 < f.option_floor <= 0.1, "forecast: option_floor must be between 0.001 and 0.1")
    _need(
        f.max_attempts >= 1 and f.calls_per_turn >= 1,
        "forecast: max_attempts and calls_per_turn must be at least 1",
    )
    _need(
        bool(config.tournaments and config.plans and config.models),
        "tournaments, plans and models must not be empty",
    )
    _need(
        all(t.platform in PLATFORMS for t in config.tournaments),
        f"tournaments: platform must be one of {', '.join(PLATFORMS)}",
    )
    _need(
        all(p.agents >= 1 and p.turns >= 1 and p.readers >= 0 and p.members >= 2 for p in config.plans),
        "plans: need at least one agent and two members",
    )
    _need(
        all(
            m.provider in ("gemini", "openrouter") and set(m.roles) <= ROLES and m.rpm > 0
            for m in config.models
        ),
        "models: check provider, roles and rpm",
    )
    return config
