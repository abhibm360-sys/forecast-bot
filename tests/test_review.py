"""The weekly self-review: official score formulas and a track record of resolved questions."""

from __future__ import annotations

import csv
import math
from dataclasses import replace

import pytest
from conftest import recorded_post
from fakes import FakeMetaculus

from forecast_bot.config import load_config
from forecast_bot.review import review
from forecast_bot.scoring import baseline_score, outcome_index, peer_score, prize_share


def test_binary_scores():
    assert baseline_score([0.3, 0.7], 1, "binary") == pytest.approx(100 * math.log(1.4) / math.log(2))
    assert baseline_score([0.5, 0.5], 0, "binary") == pytest.approx(0)


def test_multiple_choice_baseline():
    assert baseline_score([0.25] * 4, 2, "multiple_choice") == pytest.approx(0)
    assert baseline_score([0.997, 0.001, 0.001, 0.001], 0, "multiple_choice") == pytest.approx(100, abs=0.3)


def test_continuous_baseline_uses_five_percent_per_open_tail():
    pmf = [0.05] + [0.9 / 200] * 200 + [0.05]
    assert baseline_score(pmf, 100, "numeric", open_bounds=2) == pytest.approx(0)
    assert baseline_score(pmf, 0, "numeric", open_bounds=2) == pytest.approx(0)


def test_peer_scores_sum_to_zero_and_halve_for_distributions():
    probs = [0.9, 0.5, 0.2]
    scores = [
        peer_score(p, [q for j, q in enumerate(probs) if j != i], "binary") for i, p in enumerate(probs)
    ]
    assert sum(scores) == pytest.approx(0)
    assert peer_score(0.9, [0.45], "binary") == pytest.approx(100 * math.log(2))
    assert peer_score(0.9, [0.45], "numeric") == pytest.approx(50 * math.log(2))


def test_outcome_index_follows_the_platform(question):
    q = replace(question("numeric"), range_min=0.0, range_max=200.0, bins=200)
    assert outcome_index("0", q) == 1, "exactly on the lower edge is inside the range"
    assert outcome_index("200", q) == 200 and outcome_index("200.1", q) == 201 and outcome_index("-1", q) == 0
    assert outcome_index("below_lower_bound", q) == 0 and outcome_index("above_upper_bound", q) == 201
    assert outcome_index("10.5", q) == 11
    assert (
        outcome_index("yes", question("binary")) == 1
        and outcome_index("annulled", question("binary")) is None
    )
    mc = question("multiple_choice")
    assert outcome_index(mc.options[2], mc) == 2


def test_prize_share_is_squared_and_respects_the_minimum():
    shares = prize_share({"a": 300.0, "b": 100.0, "c": -50.0}, pool=1000, minimum=50)
    assert shares == {"a": pytest.approx(900), "b": pytest.approx(100), "c": 0}
    small = prize_share({"a": 300.0, "b": 20.0}, pool=1000, minimum=50)
    assert small == {"a": pytest.approx(1000), "b": 0}


@pytest.fixture
def resolved(metaculus, clock, tmp_path):
    posts = []
    for i, (p, outcome, score) in enumerate([(0.9, "yes", 21.5), (0.2, "no", 4.0), (0.7, "no", -60.0)]):
        post = recorded_post("binary")
        post["id"], q = 700 + i, post["question"]
        q.update(id=800 + i, status="resolved", resolution=outcome, title=f"Resolved {i}, with comma")
        entry = {"start_time": 1.0, "end_time": None, "forecast_values": [1 - p, p]}
        q["my_forecasts"] = {"history": [entry], "latest": entry, "score_data": {"spot_peer_score": score}}
        posts.append(post)
    never = recorded_post("binary")
    never["id"] = 799
    never["question"].update(id=899, status="resolved", resolution="yes")
    metaculus.tournaments["test-cup"] = [*posts, never]
    cfg = load_config(env={"METACULUS_TOKEN": FakeMetaculus.TOKEN})
    tournaments = tuple(
        replace(t, slug="test-cup" if i == 0 else t.slug, project_id=None, enabled=i == 0)
        for i, t in enumerate(cfg.tournaments)
    )
    return replace(
        cfg,
        tournaments=tournaments,
        endpoints={"metaculus": metaculus.url + "/api"},
        record_dir=tmp_path / "track_record",
    )


def test_review_writes_a_track_record(resolved, clock):
    summary = review(resolved, clock=clock)
    rows = list(csv.DictReader((resolved.record_dir / "scores.csv").open()))
    assert [r["question_id"] for r in rows] == ["800", "801", "802"]
    assert (rows[0]["forecast"], rows[0]["brier"], rows[0]["spot_peer"]) == ("0.900", "0.0100", "21.50")
    assert summary["questions"] == 3 and summary["spot_peer_total"] == pytest.approx(-34.5)
    assert summary["brier"] == pytest.approx((0.01 + 0.04 + 0.49) / 3, abs=1e-4)


def test_the_public_record_repeats_nothing_of_the_question(resolved, clock):
    """Metaculus's terms do not allow republishing its content, and the record goes to a public repository."""
    review(resolved, clock=clock)
    text = "".join(p.read_text() for p in resolved.record_dir.iterdir())
    assert "Resolved" not in text and "title" not in text and "resolution" not in text


def test_review_asks_only_for_questions_this_bot_has_forecast(resolved, clock, metaculus):
    review(resolved, clock=clock)
    asked = [r["query"] for r in metaculus.requests if r["path"].endswith("/posts/")]
    assert asked and all(q["forecaster_id"] == ["7"] and q["statuses"] == ["resolved"] for q in asked)


def test_review_works_without_the_account_endpoint(resolved, clock, metaculus):
    metaculus.fault("/users/me/", *[(403, {"detail": "not available"})] * 20)
    assert review(resolved, clock=clock)["questions"] == 3


def test_review_is_stable_when_repeated(resolved, clock):
    review(resolved, clock=clock)
    first = (resolved.record_dir / "scores.csv").read_text()
    review(resolved, clock=clock)
    assert (resolved.record_dir / "scores.csv").read_text() == first


def test_review_never_publishes_open_questions(resolved, clock, metaculus):
    metaculus.tournaments["test-cup"][0]["question"].update(status="open", resolution=None)
    review(resolved, clock=clock)
    assert "800" not in (resolved.record_dir / "scores.csv").read_text()
