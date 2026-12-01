"""
The weekly audit (backtest/audit.py) on a made-up review file. No network.

Run with:  uv run --with pytest python -m pytest tests -q
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

NOW = datetime(2027, 2, 1, 12, 0, tzinfo=timezone.utc)


def _q(qid, title, qtype="binary", p=None, resolution=None, peer=None, base=None, forecasted=True,
       days_ago=5, cost=None, minutes=None, closed_days_ago=3):
    return {
        "spot_scoring_time": (NOW - timedelta(days=closed_days_ago)).isoformat().replace("+00:00", "Z"),
        "question_id": qid, "post_id": qid, "title": title, "url": f"https://example.test/q/{qid}",
        "question_type": qtype, "resolution": resolution, "forecasted": forecasted,
        "forecast": {"probability_yes": p} if p is not None else None,
        "forecast_time": (NOW - timedelta(days=days_ago)).isoformat() if forecasted else None,
        "scores": {"spot_peer_score": peer, "spot_baseline_score": base} if peer is not None else None,
        "traces": [{"run_time": "2027-01-20T00:00:00Z", "cost": cost, "minutes": minutes}] if cost else [],
    }


QUESTIONS = [
    _q(1, "Will the S&P 500 close above 6000 on Jan 30?", p=0.05, resolution="no", peer=10, base=40, cost=0.5,
       minutes=4),
    _q(2, "Will Bitcoin trade above $120,000 on Jan 31?", p=0.95, resolution="yes", peer=-20, base=30, cost=0.7,
       minutes=6),
    _q(3, "Will the ceasefire hold through January?", p=0.5, resolution="yes", peer=5, base=0),
    _q(4, "How many named storms in 2027?", qtype="numeric", peer=-3, base=12),
    _q(5, "Will the summit happen?", forecasted=False, resolution="no"),
    _q(6, "Will the vote pass?", forecasted=False, closed_days_ago=-1),  # still open
    _q(7, "Old question", p=0.3, days_ago=40, closed_days_ago=35),
    _q(8, "Annulled", forecasted=False, resolution="annulled"),
    _q(10, "Closed unresolved, missed", forecasted=False, closed_days_ago=1),
]


def test_load_dedupes_by_question_id(tmp_path):
    from backtest import audit

    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"questions": QUESTIONS[:3]}))
    newer = dict(QUESTIONS[0], resolution="yes")
    b.write_text(json.dumps({"questions": [newer]}))
    loaded = audit.load([a, b])
    assert len(loaded) == 3
    assert next(q for q in loaded if q["question_id"] == 1)["resolution"] == "yes"


def test_scores_by_family_and_type():
    from backtest import audit

    fam = {row[0]: row for row in audit.scores_by(QUESTIONS, audit.family_of)}
    assert fam["markets"] == ("markets", 2, "-5.0", "+35.0")
    types = {row[0]: row for row in audit.scores_by(QUESTIONS, lambda q: q["question_type"])}
    assert types["binary"][1] == 3 and types["numeric"] == ("numeric", 1, "-3.0", "+12.0")


def test_calibration_bins():
    from backtest import audit

    rows = {row[0]: row for row in audit.calibration(QUESTIONS)}
    assert rows["0.0-0.1"] == ("0.0-0.1", 1, "0.05", "0.00")
    assert rows["0.9-1.0"] == ("0.9-1.0", 1, "0.95", "1.00")
    assert rows["0.4-0.6"] == ("0.4-0.6", 1, "0.50", "1.00")
    assert sum(r[1] for r in rows.values()) == 3  # unresolved and non-binary left out


def test_calibration_puts_one_in_the_top_bin():
    from backtest import audit

    rows = audit.calibration([_q(9, "x", p=1.0, resolution="yes")])
    assert rows == [("0.9-1.0", 1, "1.00", "1.00")]


def test_coverage_from_a_listing_uses_close_times():
    from backtest import audit

    def row(i, closed_days_ago, forecasted, resolution=None):
        return {"url": f"u{i}", "forecasted": forecasted, "resolution": resolution,
                "close_time": (NOW - timedelta(days=closed_days_ago)).isoformat()}

    listing = [row(1, 1, True), row(2, 2, False), row(3, 3, False, "annulled"), row(4, 9, False), row(5, -1, False)]
    assert audit.coverage(listing, NOW) == (2, 1, ["u2"])
    note = audit.report(QUESTIONS, NOW, None, health=[], listing=listing)
    assert "Closed in the last 7 days: 2 questions, 1 forecast by the bot" in note
    assert "| markets | 2 |" in note  # scores still from the outcome rows


def test_coverage_counts_recently_closed_questions_without_a_forecast():
    from backtest import audit

    total, forecast, missed = audit.coverage(QUESTIONS, NOW)
    # closed in the last 7 days: 1, 2, 3, 4, 5, 10 (6 is open, 7 closed 35 days ago, 8 annulled)
    assert (total, forecast) == (6, 4)
    assert missed == ["https://example.test/q/5", "https://example.test/q/10"]


def test_run_costs_and_asknews_estimate():
    from backtest import audit

    assert audit.run_costs(QUESTIONS) == (2, "0.600", "5.0")
    text = audit.asknews_estimate(QUESTIONS, 6, NOW)
    assert text.startswith("4 questions forecast in the last 30 days x 6 calls = about 24 of 1000")  # 7 is older
    assert "pass --asknews-calls-per-question" in audit.asknews_estimate(QUESTIONS, None, NOW)


def _run(conclusion, minutes_ago):
    return {"conclusion": conclusion, "createdAt": (NOW - timedelta(minutes=minutes_ago)).isoformat()}


def test_workflow_health():
    from backtest import audit

    healthy = {wf: [_run("success", 5), _run("success", 60)] for wf in audit.FORECASTING_WORKFLOWS}
    states = {wf: "active" for wf in audit.FORECASTING_WORKFLOWS}
    assert audit.workflow_health(healthy, states, NOW) == []

    fe, mb = audit.FORECASTING_WORKFLOWS
    routine = {wf: [_run("success", 5)] + [_run("cancelled", 10 + i) for i in range(50)]
               for wf in audit.FORECASTING_WORKFLOWS}
    assert audit.workflow_health(routine, states, NOW) == []  # replaced pending runs aren't failures

    sick = {fe: [_run("failure", 5), _run("timed_out", 30), _run("success", 90), _run("failure", 8 * 24 * 60)],
            mb: []}
    problems = audit.workflow_health(sick, {fe: "disabled_inactivity"}, NOW)
    text = "\n".join(problems)
    assert "disabled_inactivity" in text and f"{mb}: state is unknown" in text
    assert f"{fe}: 2 of 3 runs" in text and f"{fe}: last success over an hour ago" in text
    assert f"{mb}: no successful run" in text


def test_report_renders(tmp_path):
    from backtest import audit

    note = audit.report(QUESTIONS, NOW, 6, health=[])
    assert note.startswith("# Bot audit, 2027-02-01")
    assert "Both forecasting workflows active" in note
    assert "| markets | 2 | -5.0 | +35.0 |" in note
    assert "Missed (closed without a forecast): 2: https://example.test/q/5, https://example.test/q/10" in note
    worst = note[note.index("## Worst spot peer scores"):]
    assert worst.index("| -20.0 | markets | binary |") < worst.index("| -3.0 | series_other | numeric |")
