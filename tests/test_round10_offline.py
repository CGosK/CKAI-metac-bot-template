"""Offline tests for round 10 (benchmarks/PLAN-round10.md v2): backtest/round10.py's page-read parsing,
out-of-range classification, exact interval and transfer rule, and backtest/round9_offline.py's option floor and
exponential tails. No network, no model calls."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtest import round9_offline, round10  # noqa: E402


def test_read_result_forms():
    assert round10.read_result("Annulled") == {"status": "annulled"}
    assert round10.read_result("More than 160.5k jobs") == {"status": "beyond", "side": "above", "value": 160500.0}
    assert round10.read_result("Less than 4.5 cases")["side"] == "below"
    assert round10.read_result("17.299648M Passengers")["value"] == pytest.approx(17_299_648)
    assert round10.read_result("-6.53 pp")["value"] == -6.53
    assert round10.read_result("7.7B $")["value"] == pytest.approx(7.7e9)
    assert round10.read_result("0.1672%")["value"] == 0.1672
    assert round10.read_result("—")["status"] == "unreadable"


def test_value_beyond_a_bound_counts_as_out_of_range(tmp_path):
    item = {"tournament": "t", "kind": "NumericQuestion", "post_id": 1, "lower_bound": 12e6, "upper_bound": 17e6,
            "open_lower_bound": True, "open_upper_bound": True}
    sample = tmp_path / "s.json"
    sample.write_text(json.dumps({"seed": "x", "items": [item, {**item, "post_id": 2}, {**item, "post_id": 3}]}))
    reads = tmp_path / "r.jsonl"
    reads.write_text("\n".join(json.dumps(r) for r in [
        {"i": 0, "path": "/questions/1/", "result": "17.299648M Passengers"},
        {"i": 1, "path": "/questions/2/", "result": "15M Passengers"},
        {"i": 2, "path": "/questions/3/", "result": "Annulled"}]))
    out = round10.oor(sample, reads)
    assert (out["scored"], out["beyond"], out["annulled"]) == (2, 1, 1)
    assert out["beyond_items"][0]["side"] == "above"


def test_reads_must_match_the_sample(tmp_path):
    item = {"tournament": "t", "kind": "NumericQuestion", "post_id": 1, "lower_bound": 0, "upper_bound": 1,
            "open_lower_bound": True, "open_upper_bound": True}
    sample = tmp_path / "s.json"
    sample.write_text(json.dumps({"seed": "x", "items": [item]}))
    reads = tmp_path / "r.jsonl"
    reads.write_text(json.dumps({"i": 0, "path": "/questions/9/", "result": "0.5"}))
    with pytest.raises(SystemExit):
        round10.oor(sample, reads)


def test_clopper_pearson_known_values():
    lo, hi = round10.clopper_pearson(3, 55)
    assert lo == pytest.approx(0.01139, abs=1e-4) and hi == pytest.approx(0.15123, abs=1e-4)
    assert round10.clopper_pearson(0, 10)[0] == 0.0


def test_transfer_rule():
    oor = {"rate": 0.055, "ci95_exact": [0.01, 0.15]}
    be = {"breakeven_rate": 0.4, "bootstrap": {"ci95": [0.2, 1.0]}, "round": "9b"}
    assert "stands" in round10.rule(oor, be, True)["verdict"]
    assert "may not transfer" in round10.rule(oor, {**be, "breakeven_rate": 0.05}, True)["verdict"]
    assert "failed" in round10.rule(oor, be, False)["verdict"]


def test_option_floor_meets_floor_and_sums_to_one():
    p = round9_offline.option_floor([0.001, 0.009, 0.49, 0.5], 0.01)
    assert min(p) == pytest.approx(0.01) and sum(p) == pytest.approx(1.0)
    assert round9_offline.option_floor([0.25] * 4, 0.02) == [0.25] * 4
    assert round9_offline.option_floor([0.2, 0.8], 0.0) == [0.2, 0.8]


def test_exponential_tails_keep_tail_mass_and_validate():
    from forecasting_tools import NumericQuestion
    from forecasting_tools.data_models.numeric_report import NumericDistribution, Percentile

    q = {"lower_bound": 0.0, "upper_bound": 100.0}
    pct = [[0.1, 40.0], [0.2, 45.0], [0.4, 49.0], [0.6, 51.0], [0.8, 55.0], [0.9, 60.0]]
    t1 = round9_offline.exp_tails(q, pct)
    t0 = round9_offline.draw_cdf(q, pct)
    assert t1[0] == pytest.approx(t0[0], abs=1e-3) and t1[-1] == pytest.approx(t0[-1], abs=1e-3)
    assert all(b - a >= 5e-5 for a, b in zip(t1, t1[1:]))
    nq = NumericQuestion(question_text="x", upper_bound=100.0, lower_bound=0.0, open_upper_bound=True,
                         open_lower_bound=True, zero_point=None, cdf_size=201)
    xs = [i / 2 for i in range(201)]
    NumericDistribution.from_question([Percentile(value=x, percentile=h) for x, h in zip(xs, t1)], nq)
    assert round9_offline.exp_tails(q, [[0.1, 0.0], *pct[1:]]) is None  # p10 at a bound keeps T0


def test_transfer_rule_edge_cases():
    oor = {"rate": 0.055, "ci95_exact": [0.01, 0.15]}
    no_out = {"breakeven_rate": None, "bootstrap": {"ci95": None}, "round": "9b"}
    assert "stands" in round10.rule(oor, no_out, True)["verdict"]  # no out-of-range items: no crash
    assert "not scored yet" in round10.rule(oor, no_out, None)["verdict"]


def test_rule_step_treats_unscored_as_not_passing(tmp_path, monkeypatch):
    monkeypatch.setattr(round10, "OUT", tmp_path)
    (tmp_path / "round10-oor.json").write_text(json.dumps({"rate": 0.05, "ci95_exact": [0.01, 0.15]}))
    (tmp_path / "round10-breakeven-r9b.json").write_text(
        json.dumps({"breakeven_rate": 0.5, "bootstrap": {"ci95": [0.2, 1.0]}, "round": "9b"}))
    (tmp_path / f"round9b-r9b-t0-vs-r9b-t1-f{round10.FLOOR}-median-k3.json").write_text(
        json.dumps({"scored": False, "why": "parse failures"}))
    monkeypatch.setattr(sys, "argv", ["round10", "rule"])
    round10.main()
    out = json.loads((tmp_path / "round10-transfer-rule.json").read_text())
    assert "failed or wasn't scored" in out["verdict"]


def test_family_rules_on_known_titles():
    from backtest import families

    cases = {
        "What will be Donald Trump's approval rating on June 14, 2026?": "polls",
        "Which party will win the most votes in Spain's November 29, 2026 general election?": "elections",
        "Will the Cannes Film Festival publish its 2026 official selection before April 10, 2026?": "culture_sports",
        "How many jobs will the U.S. economy add in November 2026?": "macro",
        "Will Tesla obtain a California DMV driverless-testing or deployment permit before September 1, 2026?": "ai_tech",
        "What will be the price of Brent crude on August 28, 2026?": "markets",
        "How many mass shootings will the U.S. experience in October 2026?": "counts",
        "Will Ekrem İmamoğlu be convicted of a crime during Q4 2026?": "events",
        "What will Salesforce report for GAAP diluted EPS for Q3 FY2027?": "corporate",
    }
    for title, family in cases.items():
        assert families.classify(title) == family, title
    assert families.template_key("Jobs added in August 2026?") == families.template_key("Jobs added in July 2026?")
