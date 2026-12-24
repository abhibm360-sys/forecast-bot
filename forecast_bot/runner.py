"""One unattended run: find open questions, forecast the ones not done yet, submit, remember."""

from __future__ import annotations

import json
import os
import traceback
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .agent import ResearchFailed
from .budget import Budget
from .cache import Cache
from .clock import Clock
from .config import Config, Tournament
from .forecaster import Abstain, Forecaster
from .llm import LLM, BadKey
from .metaculus import AuthError, CommentMissing, Metaculus, MetaculusError, NotOpen, UnknownTournament
from .questions import Question
from .state import AlreadyRunning, RunLock, State
from .tools import ENDPOINTS as TOOL_ENDPOINTS
from .tools import Toolbox
from .web import Web

URGENT = timedelta(minutes=45)
KEEP_LEDGER = timedelta(days=150)
ALARM_EVERY = 24 * 3600  # seconds between failed runs for the same lasting problem
PATIENCE = {"setup": 0, "outage": 3 * 3600, "failures": 0}  # how long to wait before the first one
LATE_COMMENT = (
    "*Automated forecast: written and submitted by a bot, with no human in the loop.*\n\n"
    "The forecast is the mean of several independent model forecasts made after agentic web research. "
    "The detailed reasoning could not be posted together with the forecast because the comment service was unavailable at the time."
)


class SetupError(Exception):
    """Something the owner has to fix; the message says what."""


class NotSetUp(SetupError):
    """No secrets at all: a fresh repository, not a mistake."""


@dataclass
class Report:
    submitted: list[int] = field(default_factory=list)
    already: list[int] = field(default_factory=list)
    previewed: list[int] = field(default_factory=list)
    deferred: list[int] = field(default_factory=list)
    abstained: list[int] = field(default_factory=list)
    failed: list[int] = field(default_factory=list)
    skipped: list[int] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    exit_code: int = 0

    def counts(self) -> dict[str, int]:
        return {
            k: len(getattr(self, k))
            for k in ("submitted", "already", "previewed", "deferred", "abstained", "failed", "skipped")
        }


class Log:
    """Prints and keeps lines. Secrets are always masked; forecasts are shown only where that is
    harmless, because the logs of a public repository can be read by rival bots."""

    def __init__(self, secrets, reveal: bool, lines: list[str]):
        self.secrets = [s for s in secrets if s]
        self.reveal, self.lines = reveal, lines

    def _mask(self, text: str) -> str:
        for secret in self.secrets:
            text = text.replace(secret, "***")
        return text

    def __call__(self, message: str) -> None:
        self.lines.append(self._mask(message))
        print(self.lines[-1], flush=True)

    def private(self, message: str) -> None:
        if self.reveal:
            print(self._mask(message), flush=True)


def _on_github() -> bool:
    return os.environ.get("GITHUB_ACTIONS") == "true"


def missing_secrets(cfg: Config) -> list[str]:
    missing = []
    if "metaculus" not in cfg.keys:
        missing.append(
            "METACULUS_TOKEN is missing. Create a bot at https://www.metaculus.com/futureeval/participate/ and add its token as a secret."
        )
    if not {"gemini", "openrouter"} & set(cfg.keys):
        missing.append(
            "GEMINI_API_KEY is missing. Create a free key at https://aistudio.google.com/apikey and add it as a secret."
        )
    return missing


def build_llm(cfg: Config, state: State, clock: Clock, log) -> LLM:
    return LLM(
        cfg.models, cfg.keys, Budget(cfg.limits, state, clock), clock, endpoints=cfg.endpoints, log=log
    )


def toolbox_factory(cfg: Config, llm: LLM, clock: Clock):
    """Toolboxes for single questions that share one web client, one cache and one failure count."""
    base = cfg.endpoints.get("tools")
    endpoints = {name: f"{base}/{name}" for name in TOOL_ENDPOINTS} if base else None
    web = Web(clock, allow_private={"127.0.0.1"} if base else False)
    cache, failures = Cache(cfg.state_dir / "cache", clock), Counter()
    return lambda q: Toolbox(q, web, llm, cache, clock, endpoints, cfg.keys, failures)


def _variable(platform: str) -> str:
    return "MANTIC_TOKEN" if platform == "mantic" else "METACULUS_TOKEN"


def refused(platform: str) -> str:
    return f"{_variable(platform)} was refused by the site. Copy the token of your bot again."


def connect(cfg: Config, platform: str, clock: Clock, log, read_only: bool = False) -> Metaculus:
    """A client whose token has been checked to belong to a bot account."""
    site = Metaculus(cfg.keys[platform], cfg.base_url(platform), clock, read_only=read_only)
    variable = _variable(platform)
    try:
        me = site.me()
    except AuthError as e:
        raise SetupError(refused(platform)) from e
    if not me:
        log(f"The site does not show the account type here. {variable} has to be the token of a bot account.")
        return site
    if not me.get("is_bot"):
        raise SetupError(
            f"{variable} belongs to a personal account, not to a bot account. Use the token of your bot."
        )
    if me.get("is_primary_bot") is False:
        log("Warning: this is not your primary bot, and only the primary bot can win prizes.")
    return site


def run(
    cfg: Config,
    *,
    mode: str = "live",
    dry_run: bool = False,
    allow_live_preview: bool = False,
    clock: Clock | None = None,
) -> Report:
    """mode "live" works on the configured contests, "test" on the practice area."""
    clock, report = clock or Clock(), Report()
    log = Log(cfg.keys.values(), reveal=mode == "test" or not _on_github(), lines=report.lines)
    unattended = mode == "live" and _on_github()
    problem = None
    try:
        if missing := missing_secrets(cfg):
            raise (NotSetUp if len(missing) == 2 else SetupError)(" ".join(missing))
        if dry_run and mode == "live" and not allow_live_preview:
            raise SetupError(
                "Refused: tournament rules forbid previewing forecasts on open questions and then changing the bot. "
                "Use `test --dry-run` for the practice area, or add --allow-live-preview if you will not change anything afterwards."
            )
        with RunLock(cfg.state_dir):
            _Run(cfg, mode, dry_run, clock, log, report).go()
        problem = "failures" if report.exit_code else None
    except AlreadyRunning:
        log("There is another run in progress, so this one ends here.")
        unattended = False
    except NotSetUp as e:
        log(f"The bot is not set up yet. {e}")
        report.exit_code = 0 if unattended else 2
        unattended = False
    except SetupError as e:
        log(f"SETUP PROBLEM: {e}")
        report.exit_code, problem = 2, "setup"
    except MetaculusError as e:
        log(f"Metaculus could not be reached: {e}. The next run tries again.")
        report.exit_code, problem = 1, "outage"
    if unattended and not _alarm(State(cfg.state_dir / "state.json"), problem, clock.time()) and problem:
        log("This run is not marked as failed, so that a lasting problem does not send an email every time.")
        report.exit_code = 0
    _finish(report, log)
    return report


def _alarm(state: State, problem: str | None, now: float) -> bool:
    """Whether a problem should fail this run. GitHub sends an email for each failed run, so a
    lasting problem fails one run a day, and an outage only once it has lasted for hours."""
    open_problems = state.data["problems"]
    for name in [n for n in open_problems if n != problem]:
        del open_problems[name]
    alarm = False
    if problem:
        entry = open_problems.setdefault(problem, {"since": now, "alarmed": None})
        waited = now - entry["since"] >= PATIENCE[problem]
        alarm = waited and (entry["alarmed"] is None or now - entry["alarmed"] >= ALARM_EVERY)
        if alarm:
            entry["alarmed"] = now
    state.save()
    return alarm


def _finish(report: Report, log) -> None:
    counts = {k: v for k, v in report.counts().items() if v}
    log("Done: " + (", ".join(f"{v} {k}" for k, v in counts.items()) or "nothing to forecast"))
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        table = (
            "\n".join(f"| {k.capitalize()} | {v} |" for k, v in counts.items())
            or "| Nothing to forecast | 0 |"
        )
        with open(path, "a") as f:
            f.write(
                "### Forecast run\n\n| Questions | Count |\n|---|---|\n"
                + table
                + "\n\n"
                + "\n".join(f"- {line}" for line in report.lines[-40:])
                + "\n"
            )


class _Run:
    def __init__(self, cfg: Config, mode: str, dry_run: bool, clock: Clock, log: Log, report: Report):
        self.cfg, self.mode, self.dry_run, self.clock, self.log, self.report = (
            cfg,
            mode,
            dry_run,
            clock,
            log,
            report,
        )
        self.state = State(cfg.state_dir / "state.json")
        self.ledger: dict[str, dict] = self.state.data["questions"]
        self.sites: dict[str, Metaculus] = {}
        self.started = clock.time()

    def go(self) -> None:
        self._forget_old_entries()
        try:
            todo = self._collect()
            if todo:
                self._work(todo)
        finally:
            self.state.save()

    # Finding work -----------------------------------------------------------------------------
    def _site(self, platform: str) -> Metaculus:
        if platform not in self.sites:
            self.sites[platform] = connect(self.cfg, platform, self.clock, self.log, read_only=self.dry_run)
        return self.sites[platform]

    def _collect(self) -> list[tuple[Tournament, Question]]:
        if self.mode == "test":
            contests = [Tournament(self.cfg.test_tournament)]
        else:
            contests = [t for t in self.cfg.tournaments if t.enabled]
        todo: dict[int, tuple[Tournament, Question]] = {}
        for contest in contests:
            if contest.platform not in self.cfg.keys:
                self.log(f"{contest.slug}: no token for {contest.platform}, skipped")
                continue
            site = self._site(contest.platform)
            try:
                questions, left_out = site.open_questions(contest.key, contest.slug)
            except AuthError as e:
                raise SetupError(refused(contest.platform)) from e
            except UnknownTournament:
                self.log(f"{contest.slug}: not open yet (or renamed)")
                continue
            self.log(f"{contest.slug}: {len(questions)} open question(s)")
            for reason in left_out:
                self.log(f"  left out {reason}")
            for q in questions:
                if q.question_id not in todo and self._wanted(site, q):
                    todo[q.question_id] = (contest, q)
        if self.mode == "test":  # one of each type shows that everything works and saves quota
            todo = {q.type: (contest, q) for contest, q in reversed(todo.values())}
        now = self.clock.now()
        return sorted(
            todo.values(),
            key=lambda item: (item[1].close_time - now > URGENT, item[0].priority, item[1].close_time),
        )

    def _wanted(self, site: Metaculus, q: Question) -> bool:
        entry = self.ledger.get(str(q.question_id), {})
        if entry.get("status") == "comment_pending" and not self.dry_run:
            self._finish_comment(site, q, entry)
        if not self.dry_run and (
            q.already_forecast or entry.get("status") in ("submitted", "comment_pending")
        ):
            self.report.already.append(q.question_id)
            return False
        if entry.get("attempts", 0) >= self.cfg.forecast.max_attempts:
            self.report.skipped.append(q.question_id)
            return False
        if tries := entry.get("attempts", 0):
            again = datetime.fromisoformat(entry["time"]) + timedelta(
                minutes=self.cfg.forecast.retry_minutes * tries
            )
            now = self.clock.now()
            if now < again and q.close_time - now > URGENT:
                self.report.deferred.append(q.question_id)
                self.log(f"question {q.question_id}: next try after {again:%H:%M} UTC")
                return False
        return True

    def _finish_comment(self, site: Metaculus, q: Question, entry: dict) -> None:
        try:
            site.add_comment(q, LATE_COMMENT)
            entry["status"] = "submitted"
            self.log(f"question {q.question_id}: the missing comment was added")
        except MetaculusError as e:
            self.log(f"question {q.question_id}: the comment is still missing ({e})")

    def _forget_old_entries(self) -> None:
        oldest = (self.clock.now() - KEEP_LEDGER).isoformat()
        for key in [k for k, e in self.ledger.items() if e.get("time", oldest) < oldest]:
            del self.ledger[key]

    # Doing it ---------------------------------------------------------------------------------
    def _work(self, todo: list[tuple[Tournament, Question]]) -> None:
        settings = self.cfg.forecast
        llm = build_llm(self.cfg, self.state, self.clock, self.log)
        try:
            llm.discover()
        except BadKey as e:
            if "openrouter" not in self.cfg.keys:
                raise SetupError(str(e)) from e
            self.log(str(e))
        forecaster = Forecaster(
            llm,
            toolbox_factory(self.cfg, llm, self.clock),
            self.clock,
            plans=self.cfg.plans,
            limits=settings.pool_limits,
            min_members=settings.min_members,
            minutes=settings.minutes_per_question,
            calls_per_turn=settings.calls_per_turn,
            expected_per_day=settings.expected_per_day if self.mode == "live" else 0,
            python=settings.python,
        )
        for i, (contest, q) in enumerate(todo):
            if self.clock.time() - self.started > settings.max_run_minutes * 60:
                self.report.deferred += [other.question_id for _, other in todo[i:]]
                self.log(f"Time limit for one run reached; {len(todo) - i} question(s) wait for the next run")
                break
            self._one(forecaster, self.sites[contest.platform], q, waiting=len(todo) - i)
            self.state.save()
        used = {m: e["used"] for m, e in self.state.data["usage"].get("models", {}).items() if e["used"]}
        self.log(f"Model requests today: {', '.join(f'{m} {n}' for m, n in used.items()) or 'none'}")
        if self.report.failed and not (self.report.submitted or self.report.previewed):
            self.report.exit_code = 1

    def _one(self, forecaster: Forecaster, site: Metaculus, q: Question, waiting: int) -> None:
        name = f"question {q.question_id} ({q.type}, {q.tournament})"
        entry = self.ledger.get(str(q.question_id), {})
        began = self.clock.time()

        def note(status: str, attempts: int = 0) -> None:
            if not self.dry_run:
                self.ledger[str(q.question_id)] = {
                    "status": status, "post": q.post_id, "tournament": q.tournament,
                    "attempts": entry.get("attempts", 0) + attempts, "time": self.clock.now().isoformat(timespec="seconds"),
                }  # fmt: skip

        try:
            outcome = forecaster.forecast(q, waiting)
            took = f"{self.clock.time() - began:.0f} s, plan {outcome.plan.name}, {len(outcome.members)} of {outcome.plan.members} forecasts"
            self.log.private(f"\n{q.title}\n{q.url}\n{outcome.summary(q)}")
            if self.dry_run:
                self.log.private(
                    f"DRY RUN, not sent:\n{json.dumps(outcome.payload)[:1500]}\n{outcome.comment}"
                )
                self.report.previewed.append(q.question_id)
                self.log(f"{name}: DRY RUN finished ({took})")
                return
            note("submitting")
            self.state.save()
            how = site.submit(q, outcome.payload, outcome.comment)
            note("submitted")
            self.report.submitted.append(q.question_id)
            self.log(f"{name}: submitted ({how}; {took})")
        except Abstain as e:
            if e.quota:
                self.report.deferred.append(q.question_id)
                self.log(f"{name}: waits for the next run, {e}")
            else:
                note("open", attempts=1)
                self.report.abstained.append(q.question_id)
                self.log(f"{name}: no forecast, {e}")
        except CommentMissing as e:
            note("comment_pending")
            self.report.submitted.append(q.question_id)
            self.log(f"{name}: submitted, but {e}. The next run adds it")
        except NotOpen as e:
            note("open", attempts=1)
            self.report.skipped.append(q.question_id)
            self.log(f"{name}: skipped, {e}")
        except AuthError as e:
            raise SetupError(
                "The token was refused while submitting. Copy the token of your bot again."
            ) from e
        except (MetaculusError, ResearchFailed) as e:
            note("open", attempts=1)
            self.report.failed.append(q.question_id)
            self.log(f"{name}: failed, {e}")
        except Exception as e:  # a bug on one question must not cost the others
            note("open", attempts=1)
            self.report.failed.append(q.question_id)
            self.log(f"{name}: failed, unexpected {type(e).__name__}")
            self.log.private(traceback.format_exc())
