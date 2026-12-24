"""The weekly look back: official scores of this bot's resolved forecasts, saved in track_record/.

Only resolved questions are written, so nothing here can help a rival, and only this bot's own
forecasts and scores: Metaculus's terms do not allow republishing its questions. The commit also
keeps the repository active, which stops GitHub from pausing the schedule after 60 quiet days.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict

from .clock import Clock
from .config import Config
from .metaculus import UnknownTournament
from .questions import SkippedPost, parse_post
from .runner import Log, connect
from .scoring import outcome_index

COLUMNS = (
    "question_id",
    "post_id",
    "tournament",
    "type",
    "closed",
    "forecast",  # what this bot gave to the outcome that came true; for yes/no questions, to yes
    "brier",
    "spot_peer",
    "spot_baseline",
)


def _rows(cfg: Config, clock: Clock, log):
    sites: dict = {}
    for contest in cfg.tournaments:
        if not contest.enabled or contest.platform not in cfg.keys:
            continue
        if contest.platform not in sites:
            sites[contest.platform] = connect(cfg, contest.platform, clock, log, read_only=True)
        site = sites[contest.platform]
        try:
            posts = site.resolved_posts(contest.key)
        except UnknownTournament:
            continue
        for post in posts:
            raws = (post.get("group_of_questions") or {}).get("questions") or [post.get("question") or {}]
            by_id = {r.get("id"): r for r in raws}
            try:
                questions = parse_post(post, contest.slug, site.site)
            except SkippedPost:
                continue
            for q in questions:
                index = outcome_index(q.resolution, q) if q.status == "resolved" else None
                mine = (by_id[q.question_id].get("my_forecasts") or {}).get("latest") or {}
                values = mine.get("forecast_values")
                if index is None or not values:
                    continue
                if q.bins:  # stored as a CDF; what counts is the mass in the winning bin
                    pmf = [
                        values[0],
                        *(b - a for a, b in zip(values, values[1:], strict=False)),
                        1 - values[-1],
                    ]
                    shown = f"{pmf[index]:.4f}"
                else:
                    shown = f"{values[1] if q.type == 'binary' else values[index]:.3f}"
                brier = f"{(values[1] - index) ** 2:.4f}" if q.type == "binary" else ""
                scores = (by_id[q.question_id]["my_forecasts"]).get("score_data") or {}

                def number(name, scores=scores):
                    return "" if scores.get(name) is None else f"{scores[name]:.2f}"

                yield {
                    "question_id": q.question_id, "post_id": q.post_id, "tournament": q.tournament, "type": q.type,
                    "closed": q.close_time.date().isoformat(), "forecast": shown, "brier": brier,
                    "spot_peer": number("spot_peer_score"), "spot_baseline": number("spot_baseline_score"),
                }  # fmt: skip


def review(cfg: Config, clock: Clock | None = None, log=None) -> dict:
    clock = clock or Clock()
    log = log or Log(cfg.keys.values(), reveal=False, lines=[])
    path = cfg.record_dir / "scores.csv"
    rows: dict[str, dict] = {}
    if path.exists():  # finished contests stay in the record after they leave config.toml
        with path.open(newline="") as f:
            rows = {r["question_id"]: r for r in csv.DictReader(f)}
    for row in _rows(cfg, clock, log):
        rows[str(row["question_id"])] = {k: str(v) for k, v in row.items()}
    ordered = sorted(rows.values(), key=lambda r: (r["closed"], int(r["question_id"])))
    peers, by_type, brier = [], defaultdict(list), []
    for r in ordered:
        if r["spot_peer"]:
            peers.append(float(r["spot_peer"]))
            by_type[r["type"]].append(peers[-1])
        if r["brier"]:
            brier.append(float(r["brier"]))
    summary = {
        "questions": len(ordered),
        "spot_peer_total": round(sum(peers), 2),
        "spot_peer_average": round(sum(peers) / len(peers), 2) if peers else None,
        "spot_peer_by_type": {
            k: {"questions": len(v), "average": round(sum(v) / len(v), 2)} for k, v in sorted(by_type.items())
        },
        "brier": round(sum(brier) / len(brier), 4) if brier else None,
    }
    cfg.record_dir.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(ordered)
    (cfg.record_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    log(f"{len(ordered)} resolved question(s), average spot peer score {summary['spot_peer_average']}")
    return summary
