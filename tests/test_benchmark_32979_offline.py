"""Offline tests for backtest/benchmark_32979.py: the pool rule, the draw and the gap measures. No network."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backtest import benchmark_32979 as b  # noqa: E402

SERIES = {"slug": b.SERIES}


def post(pid, questions, tournament=None, series=(SERIES,)):
    projects = {"question_series": list(series)}
    if tournament:
        projects["tournament"] = [{"slug": tournament}]
    if len(questions) == 1:
        return {"id": pid, "projects": projects, "question": questions[0]}
    return {"id": pid, "projects": projects, "group_of_questions": {"questions": questions}}


def q(qid, kind="binary", status="open", cp=None):
    agg = {"recency_weighted": {"latest": {"forecast_values": [1 - cp, cp]} if cp is not None else None}}
    return {"id": qid, "type": kind, "status": status, "aggregations": agg, "title": f"Q{qid}"}


def test_pool_excludes_tournaments_and_competition_series():
    assert b.post_ok(post(1, [q(1)]))
    assert not b.post_ok(post(1, [q(1)], tournament="acx-2026"))
    assert not b.post_ok(post(1, [q(1)], series=(SERIES, {"slug": "minibench-2026-01-19"})))
    assert not b.post_ok(post(1, [q(1)], series=({"slug": "other"},)))


def test_bands_mirror_around_one_half():
    assert [b.band(p) for p in (0.01, 0.03, 0.97, 0.99)] == [0, 0, 0, 0]
    assert [b.band(p) for p in (0.1, 0.9, 0.3)] == [1, 1, 1]
    assert [b.band(p) for p in (0.31, 0.5, 0.69)] == [2, 2, 2]


def test_pick_takes_non_binary_first_caps_posts_and_skips_closed(monkeypatch):
    monkeypatch.setattr(b, "N_TOTAL", 5)
    posts = [
        post(1, [q(10, "numeric"), q(11, "numeric"), q(12, "numeric")]),  # capped at 2
        post(2, [q(20, "date")]),
        post(3, [q(30, cp=0.01)]),
        post(4, [q(40, cp=0.5)]),
        post(5, [q(50, cp=0.2), q(51, status="closed", cp=0.2)]),
        post(6, [q(60, cp=0.5)], tournament="acx-2026"),
    ]
    picked = b.pick(posts)
    ids = {x["question_id"] for x in picked}
    assert len(picked) == 5 and {20} <= ids and len(ids & {10, 11, 12}) == 2
    assert not ids & {51, 60}


def test_gap_binary_clips_both_sides_to_the_bot_clamp():
    cp = {"latest": {"forecast_values": [0.999, 0.001]}}
    assert b.gap("binary", {"p": 0.01}, cp) == pytest.approx(0.0)  # the clamp alone is no gap
    assert b.gap("binary", {"p": 0.5}, cp) == pytest.approx(abs(b.logit(0.5) - b.logit(0.01)))


def test_gap_continuous_is_mean_cdf_difference_and_handles_censored_medians():
    ramp = [i / 200 for i in range(201)]
    cp = {"latest": {"forecast_values": ramp}}
    assert b.gap("numeric", {"cdf": ramp}, cp) == pytest.approx(0.0, abs=1e-12)
    censored = {"latest": {"forecast_values": [0.0] * 201}}  # all mass beyond the upper bound: median at 1, IQR 0
    assert b.gap("date", {"cdf": ramp}, censored) == pytest.approx(0.5)
    assert b.gap("numeric", {"cdf": ramp[:100]}, cp) is None  # a CDF of the wrong length isn't compared


def test_gap_multiple_choice_is_total_variation_by_option_name():
    cp = {"latest": {"forecast_values": [0.2, 0.8]}, "options": ["A", "B"]}
    assert b.gap("multiple_choice", {"probs": {"B": 0.5, "A": 0.5}}, cp) == pytest.approx(0.3)


def test_compare_ranks_within_type_and_lists_lost(tmp_path):
    results = tmp_path / "results.jsonl"
    rows = [{"question_id": i, "forecast": {"p": p}} for i, p in ((1, 0.5), (2, 0.9), (3, 0.1))]
    # question 3 matches the CP exactly
    rows.append({"question_id": 4, "lost": True})
    results.write_text("".join(json.dumps(r) + "\n" for r in rows))
    snap = tmp_path / "snap.json"
    snap.write_text(json.dumps({"questions": {str(i): {"type": "binary", "latest": {"forecast_values": [0.9, 0.1]}}
                                              for i in (1, 2, 3, 4)}}))
    b.compare(str(results), str(snap))
    out = json.loads((tmp_path / "compare-snap.json").read_text())
    assert [r["question_id"] for r in out["review"]][:2] == [2, 1]
    assert [r["question_id"] for r in out["lost"]] == [4]


def test_compare_lists_cp_outside_the_clamp(tmp_path):
    results = tmp_path / "results.jsonl"
    results.write_text(json.dumps({"question_id": 1, "forecast": {"p": 0.01}}) + "\n")
    snap = tmp_path / "snap.json"
    snap.write_text(json.dumps({"questions": {"1": {"type": "binary", "latest": {"forecast_values": [0.998, 0.002]}}}}))
    b.compare(str(results), str(snap))
    out = json.loads((tmp_path / "compare-snap.json").read_text())
    assert out["cp_outside_clamp"] == [{"question_id": 1, "cp": 0.002}]
    assert out["all"][0]["gap"] == pytest.approx(0.0)


def test_gap_multiple_choice_refuses_unmatched_names_and_missing_values():
    cp = {"latest": {"forecast_values": [0.2, 0.8]}, "options": ["A", "B"]}
    assert b.gap("multiple_choice", {"probs": {"A": 0.5, "C": 0.5}}, cp) is None
    cp_none = {"latest": {"forecast_values": [0.2, None]}, "options": ["A", "B"]}
    assert b.gap("multiple_choice", {"probs": {"A": 0.5, "B": 0.5}}, cp_none) is None


def test_compare_lists_not_run_and_errors_and_never_overwrites(tmp_path):
    results = tmp_path / "results.jsonl"
    results.write_text(json.dumps({"question_id": 1, "forecast_error": "ValueError: x"}) + "\n")
    snap = tmp_path / "snap.json"
    snap.write_text(json.dumps({"questions": {k: {"type": "binary", "latest": {"forecast_values": [0.5, 0.5]}}
                                              for k in ("1", "2")}}))
    b.compare(str(results), str(snap))
    out = json.loads((tmp_path / "compare-snap.json").read_text())
    assert out["not_run"] == [2] and out["forecast_error"] == [1]
    with pytest.raises(SystemExit):
        b.compare(str(results), str(snap))


def test_gap_binary_with_missing_cp_value_is_none():
    assert b.gap("binary", {"p": 0.5}, {"latest": {"forecast_values": [None, None]}}) is None
