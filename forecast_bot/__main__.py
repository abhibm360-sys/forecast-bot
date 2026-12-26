"""Command line: python -m forecast_bot run | test | check | review"""

from __future__ import annotations

import argparse
import sys

from .clock import Clock
from .config import ConfigError, load_config
from .llm import BadKey, LLMError
from .metaculus import AuthError, MetaculusError, UnknownTournament
from .runner import Log, SetupError, build_llm, connect, missing_secrets, refused, run
from .state import State


def check(cfg, clock: Clock | None = None) -> int:
    """Test every connection the bot needs, without forecasting anything."""
    log, clock, bad = Log(cfg.keys.values(), reveal=False, lines=[]), clock or Clock(), 0

    def step(name, action):
        nonlocal bad
        try:
            log(f"OK       {name}: {action()}")
        except (SetupError, MetaculusError, LLMError) as e:
            bad += 1
            log(f"PROBLEM  {name}: {e}")

    for problem in missing_secrets(cfg):
        bad += 1
        log(f"PROBLEM  {problem}")
    if bad:
        return 2
    state = State(cfg.state_dir / "state.json")
    llm = build_llm(cfg, state, clock, log)

    def account():
        site = connect(cfg, "metaculus", clock, log, read_only=True)
        found = []
        contests = [(cfg.test_tournament, cfg.test_tournament)]
        contests += [(t.key, t.slug) for t in cfg.tournaments if t.enabled and t.platform == "metaculus"]
        for key, name in contests:
            try:
                found.append(f"{name} {len(site.open_questions(key, name)[0])} open")
            except AuthError as e:
                raise SetupError(refused("metaculus")) from e
            except UnknownTournament:
                found.append(f"{name} not open yet")
        return "the token works; " + ", ".join(found)

    def models():
        try:
            llm.discover()
        except BadKey:
            if "openrouter" not in cfg.keys:
                raise
        names = [m.id for m in llm.available("forecast")]
        reply = llm.complete(
            "forecast", "Answer in JSON.", [{"role": "user", "text": 'Reply with {"ready": true}'}]
        )
        return f"{len(names)} free models ({', '.join(names)}); {reply.model} answered"

    step("Metaculus", account)
    step("Free models", models)
    fatal = bad
    # Google Search grounding is not free for new Google projects (Gemini 3 and later), so a failure here is a note,
    # not a problem: the web_search tool falls back to a keyless search engine.
    if any(m.id for m in cfg.models if "search" in m.roles):
        step("Google Search", lambda: f"{len(llm.search('today in the news').sources)} sources found")
    else:
        log("SKIP     Google Search: no search model configured; web search uses the keyless engine")
    state.save()
    log(
        "Everything works."
        if not bad
        else f"{bad} problem(s). Search problems are not fatal: the bot has other sources."
    )
    return 0 if not fatal else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="forecast_bot", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("run", help="forecast the open questions of the configured contests")
    live.add_argument("--dry-run", action="store_true", help="show the forecasts instead of sending them")
    live.add_argument(
        "--allow-live-preview", action="store_true", help="allow --dry-run on open tournament questions"
    )
    test = commands.add_parser("test", help="forecast the practice area")
    test.add_argument("--dry-run", action="store_true", help="show the forecasts instead of sending them")
    commands.add_parser("check", help="test the token, the models and the search")
    commands.add_parser("review", help="save the scores of resolved forecasts to track_record/")
    args = parser.parse_args(argv)
    try:
        cfg = load_config()
        if args.command == "check":
            return check(cfg)
        if args.command == "review":
            from .review import review

            if "metaculus" not in cfg.keys:
                raise SetupError("METACULUS_TOKEN is missing.")
            review(cfg)
            return 0
        mode = "test" if args.command == "test" else "live"
        return run(
            cfg,
            mode=mode,
            dry_run=args.dry_run,
            allow_live_preview=getattr(args, "allow_live_preview", False),
        ).exit_code
    except (ConfigError, SetupError, MetaculusError) as e:
        print(f"PROBLEM: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
