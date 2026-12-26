"""Days of unattended operation in fast motion: questions open at random hours, scheduled runs get
lost, and the model service enforces a small daily quota. Checks scheduling and quota handling,
not how good the forecasts are."""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from conftest import TYPES, recorded_post
from fakes import FakeClock, FakeLLM, FakeMetaculus, gemini_429
from test_runner import scripted

from forecast_bot.budget import Model, pacific_day
from forecast_bot.config import load_config
from forecast_bot.runner import run

SEARCH = "gemini-test-search"


def operate(tmp_path, *, days: float, per_day: int, quota: int, delivered: float, seed: int = 3) -> dict:
    rnd = random.Random(seed)
    clock = FakeClock(datetime(2027, 1, 18, 8, 0, tzinfo=UTC))  # midnight Pacific
    start, site, llm = clock.now(), FakeMetaculus(), FakeLLM()
    site.now, cooperative, asked = clock.now, scripted(site), Counter()

    def service(model, prompt, body):
        key = (model, pacific_day(clock.time()))
        asked[key] += 1
        if asked[key] > (500 if model == SEARCH else quota):
            return gemini_429("day", "30000s")
        clock.t += 8
        last = body["contents"][-1]["parts"][0]["text"]
        turns_used = sum(c["role"] == "model" for c in body["contents"])
        if not body.get("tools") and "Forecast now" not in last and turns_used < 4:
            return json.dumps(
                {"notes": "more", "calls": [{"tool": "calculate", "args": {"expression": f"{turns_used}+1"}}]}
            )
        return cooperative(model, prompt, body)

    llm.script = service
    posts = []
    for i in range(int(days * per_day)):
        post = recorded_post(rnd.choice(TYPES))
        q = post["question"]
        post["id"], q["id"], q["title"] = 1000 + i, 5000 + i, f"{q['title']} #{i}#"
        opens = start + timedelta(days=rnd.random() * days)
        closes = opens + timedelta(hours=3)
        for item in (post, q):
            item["open_time"] = opens.isoformat()
            item["scheduled_close_time"] = item["actual_close_time"] = closes.isoformat()
            item["scheduled_resolve_time"] = (closes + timedelta(days=20)).isoformat()
        posts.append((opens, closes, post))
    cfg = load_config(env={"METACULUS_TOKEN": FakeMetaculus.TOKEN, "GEMINI_API_KEY": FakeLLM.KEY})
    cfg = replace(cfg, models=cfg.models + (Model(SEARCH, "gemini", ("search",), rpm=10, daily=500),))
    llm.models = [m.id for m in cfg.models]
    cfg = replace(
        cfg,
        tournaments=(replace(cfg.tournaments[0], slug="cup", project_id=None),),
        state_dir=tmp_path / "state",
        endpoints={"metaculus": site.url + "/api", "gemini": llm.url + "/v1beta", "tools": llm.url + "/none"},
    )
    seen, codes = set(), Counter()
    slot = start
    while slot < start + timedelta(days=days, hours=3):
        clock.t = max(clock.t, slot.timestamp())
        slot += timedelta(minutes=15)
        if clock.now() >= slot or rnd.random() > delivered:
            continue
        site.tournaments["cup"] = [p for opens, closes, p in posts if opens <= clock.now() < closes]
        seen |= {p["question"]["id"] for p in site.tournaments["cup"]}
        codes[run(cfg, clock=clock).exit_code] += 1
    site.close()
    llm.close()
    refused = max((n - quota for (model, _), n in asked.items() if model != SEARCH), default=0)
    return {
        "seen": seen,
        "forecasts": Counter(f["question"] for f in site.accepted),
        "comments": len(site.comments),
        "codes": codes,
        "refused": refused,
    }


def test_days_of_operation_on_a_small_quota(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    result = operate(tmp_path, days=2, per_day=8, quota=20, delivered=0.6)
    forecasts = result["forecasts"]
    assert max(forecasts.values()) == 1, "never two forecasts for one question"
    assert result["comments"] == len(forecasts), "every forecast has its comment"
    assert len(forecasts) >= 0.9 * len(result["seen"]) and set(forecasts) <= result["seen"]
    assert set(result["codes"]) == {0}
    assert result["refused"] <= 4, "a used-up model is not asked over and over"
