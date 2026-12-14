"""
Offline tests of BINARY_POOL (pooling.py), the per-draw rows in the drill and benchmark results files, and the
pooling screen (backtest/explore_pooling.py). No network, no model calls, nothing published.

Run with:  uv run --with pytest python -m pytest tests -q
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ckai_bot  # noqa: E402
import pooling  # noqa: E402
from backtest import explore_pooling, score  # noqa: E402
from test_ckai_bot_offline import BINARY_BY_MODEL, MODELS, _install_fakes, _questions  # noqa: E402


@pytest.fixture(autouse=True)
def offline_env(monkeypatch):
    monkeypatch.setenv("FORECASTER_MODELS", ",".join(MODELS))
    monkeypatch.setenv("RESEARCHER_MODEL", "no_research")
    monkeypatch.setenv("SUMMARIZER_MODEL", "openrouter/test/summarizer")
    monkeypatch.setenv("PARSER_MODEL", "openrouter/test/parser")
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test-not-a-real-key")
    for var in ("REASONING_EFFORT", "WIKI_RESEARCH", "WIKI_HELPER_MODEL", "PROMPT_VERSION", "PROMPT_ARM",
                "PROMPT_EVIDENCE", "PREDICTIONS_PER_QUESTION", "FORECASTER_MAX_TOKENS", "NUMERIC_PERCENTILES",
                "NUMERIC_TAIL_FLOOR", "BINARY_POOL", "CI", "GITHUB_ACTIONS"):
        monkeypatch.delenv(var, raising=False)
    yield


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


# pooling.py


def test_median_pool_is_the_library_median():
    for draws in ([0.2, 0.4, 0.6], [0.1, 0.9], [0.3], [0.05, 0.05, 0.5, 0.7]):
        assert pooling.pool_binary(draws, "median") == statistics.median(draws)


def test_logodds_pool_is_the_geometric_mean_of_odds():
    draws = [0.2, 0.4, 0.6]
    want = sigmoid(statistics.fmean(math.log(p / (1 - p)) for p in draws))
    assert pooling.pool_binary(draws, "logodds") == pytest.approx(want)
    assert pooling.pool_binary([0.3, 0.3, 0.3], "logodds") == pytest.approx(0.3)
    assert pooling.pool_binary([0.25, 0.75], "logodds") == pytest.approx(0.5)  # symmetric draws: 50%


def test_logodds_pool_clips_extreme_draws_to_the_template_range():
    assert pooling.pool_binary([0.0], "logodds") == pytest.approx(0.01)
    assert pooling.pool_binary([1.0, 1.0], "logodds") == pytest.approx(0.99)
    # One draw at 0 counts as 1%, not minus infinity.
    assert pooling.pool_binary([0.0, 0.5, 0.5], "logodds") == pytest.approx(
        sigmoid((math.log(0.01 / 0.99)) / 3))


def test_pool_refuses_bad_input():
    with pytest.raises(ValueError, match="empty"):
        pooling.pool_binary([], "logodds")
    with pytest.raises(ValueError, match="from 0 to 1"):
        pooling.pool_binary([1.2], "median")
    with pytest.raises(ValueError, match="Unknown binary pool"):
        pooling.pool_binary([0.5], "mean")


# BINARY_POOL in the bot


def test_binary_pool_setting(monkeypatch):
    assert ckai_bot.binary_pool() == "median"
    monkeypatch.setenv("BINARY_POOL", " LogOdds ")
    assert ckai_bot.binary_pool() == "logodds"
    monkeypatch.setenv("BINARY_POOL", "mean")
    with pytest.raises(ValueError, match="BINARY_POOL"):
        ckai_bot.build_bot(publish=False, forecaster_models=MODELS)


def _run_all(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch)
    bot = ckai_bot.build_bot(publish=False, forecaster_models=MODELS)
    bot.folder_to_save_reports_to = None
    questions = _questions()
    reports = asyncio.run(bot.forecast_questions(questions, return_exceptions=True))
    assert not [r for r in reports if isinstance(r, BaseException)], reports
    return bot, questions, reports


def test_logodds_changes_binary_questions_only(monkeypatch, tmp_path):
    _, _, default = _run_all(monkeypatch, tmp_path)
    assert default[0].prediction == pytest.approx(0.4)  # the median, unchanged by default
    monkeypatch.setenv("BINARY_POOL", "logodds")
    _, _, logodds = _run_all(monkeypatch, tmp_path)
    draws = list(BINARY_BY_MODEL.values()) * 2
    assert logodds[0].prediction == pytest.approx(pooling.pool_binary(draws, "logodds"))
    assert logodds[0].prediction == pytest.approx(0.3865, abs=1e-4)
    for a, b in zip(default[1:], logodds[1:]):  # multiple choice, numeric, date: the library's pooling
        assert str(a.prediction) == str(b.prediction)


def test_every_draw_is_recorded_with_its_model(monkeypatch, tmp_path):
    bot, questions, _ = _run_all(monkeypatch, tmp_path)
    for q in questions:
        rows = bot.draws[ckai_bot.draw_key(q)]
        assert sorted(m for m, _ in rows) == sorted(MODELS * 2)
    binary = bot.draws[ckai_bot.draw_key(questions[0])]
    for model, value in binary:
        assert value == BINARY_BY_MODEL[model.rsplit("/", 1)[-1]]


def test_results_files_carry_the_draws(monkeypatch, tmp_path):
    bot, questions, reports = _run_all(monkeypatch, tmp_path)
    bench = tmp_path / "bench.jsonl"
    ckai_bot.write_benchmark_results(bench, questions, reports, bot.draws)
    rows = [json.loads(line) for line in bench.read_text().splitlines()]
    assert [len(r["draws"]) for r in rows] == [6, 6, 6, 6]
    assert {d["model"] for d in rows[0]["draws"]} == set(MODELS)
    assert sorted(d["p"] for d in rows[0]["draws"]) == sorted(list(BINARY_BY_MODEL.values()) * 2)
    assert set(rows[1]["draws"][0]["probs"]) == {"Red", "Blue", "Green"}
    assert len(rows[2]["draws"][0]["cdf"]) == 201

    drill = tmp_path / "drill.jsonl"
    ckai_bot.write_drill_results(drill, questions, reports, bot.draws)
    rows = [json.loads(line) for line in drill.read_text().splitlines()]
    assert rows[0]["forecast"] == {"p": pytest.approx(0.4)} and len(rows[0]["draws"]) == 6
    assert "prediction" in rows[0]  # the earlier field stays for backtest.drill summary


def test_results_files_without_draws_are_unchanged(monkeypatch, tmp_path):
    _, questions, reports = _run_all(monkeypatch, tmp_path)
    for write in (ckai_bot.write_benchmark_results, ckai_bot.write_drill_results):
        path = tmp_path / f"{write.__name__}.jsonl"
        write(path, questions, reports)
        for row in map(json.loads, path.read_text().splitlines()):
            assert "draws" not in row
            if write is ckai_bot.write_drill_results:
                assert "forecast" not in row


def test_a_lost_question_has_no_draws_row(tmp_path):
    q = _questions()[0]
    path = tmp_path / "r.jsonl"
    ckai_bot.write_benchmark_results(path, [q], [ValueError("boom")], {})
    row = json.loads(path.read_text())
    assert row["lost"] and "draws" not in row


def test_uneven_predictions_per_question_warns(monkeypatch, caplog):
    monkeypatch.setenv("PREDICTIONS_PER_QUESTION", "5")
    with caplog.at_level(logging.WARNING, logger="ckai_bot"):
        ckai_bot.build_bot(publish=False, forecaster_models=MODELS)
    assert "isn't a multiple" in caplog.text
    caplog.clear()
    monkeypatch.setenv("PREDICTIONS_PER_QUESTION", "6")
    with caplog.at_level(logging.WARNING, logger="ckai_bot"):
        ckai_bot.build_bot(publish=False, forecaster_models=MODELS)
    assert "isn't a multiple" not in caplog.text


# backtest/explore_pooling.py


def _questions_file(tmp_path, n=30):
    qs = [{"id": f"q{i}", "group": f"g{i}", "resolution_date": f"2026-09-{1 + i % 28:02d}",
           "outcome": i % 2, "crowd": 0.5} for i in range(n)]
    path = tmp_path / "questions.json"
    path.write_text(json.dumps({"sha256": "abc", "questions": qs}))
    return path, qs


def _batch(tmp_path, name, preds, sha="abc"):
    d = tmp_path / "runs" / name
    d.mkdir(parents=True)
    (d / "launch.txt").write_text(f"questions_sha256: {sha}\nreverse: off\n")
    (d / "predictions.jsonl").write_text("".join(
        json.dumps({"id": qid, "prediction": p}) + "\n" for qid, ps in preds.items() for p in ps))


def test_screen_on_identical_draws_finds_no_difference(tmp_path):
    _, qs = _questions_file(tmp_path)
    draws = {q["id"]: [0.7 if q["outcome"] else 0.3] * 5 for q in qs}
    result = explore_pooling.analyse(qs, draws)
    assert result["log_gain_logodds_over_median"]["mean"] == pytest.approx(0)
    assert result["mean_abs_logodds_minus_median"] == pytest.approx(0)
    assert not result["recommend_confirmation_run"]


def test_screen_rewards_logodds_when_a_confident_minority_is_right(tmp_path):
    _, qs = _questions_file(tmp_path)
    # Three hedging draws near 50%, two confident draws on the right side: the median hedges, logodds doesn't.
    draws = {q["id"]: ([0.95, 0.95, 0.55, 0.5, 0.45] if q["outcome"] else [0.05, 0.05, 0.45, 0.5, 0.55])
             for q in qs}
    result = explore_pooling.analyse(qs, draws)
    assert result["log_gain_logodds_over_median"]["mean"] > 0.05
    assert result["log_gain_logodds_over_median"]["ci95"][0] > 0
    assert result["recommend_confirmation_run"]


def test_screen_draws_within_and_across(tmp_path):
    preds_a = {"q1": [0.2] * 5, "q2": [0.3] * 3}
    preds_b = {"q1": [0.6] * 4, "q2": [0.4] * 5}
    assert explore_pooling.draws_within(preds_a, 5) == {"q1": [0.2] * 5}
    across = explore_pooling.draws_across([preds_a, preds_b], 3)
    assert across == {"q1": [0.2] * 3 + [0.6] * 3, "q2": [0.3] * 3 + [0.4] * 3}


def test_screen_cli_writes_once(monkeypatch, tmp_path):
    path, qs = _questions_file(tmp_path)
    monkeypatch.setattr(score, "QUESTIONS", path)
    monkeypatch.setattr(score, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(score, "OUT", tmp_path / "out")
    _batch(tmp_path, "opus", {q["id"]: [0.6, 0.7, 0.8] if q["outcome"] else [0.2, 0.3, 0.4] for q in qs})
    _batch(tmp_path, "sonnet", {q["id"]: [0.55, 0.6, 0.9] if q["outcome"] else [0.1, 0.4, 0.45] for q in qs})
    monkeypatch.setattr(sys, "argv", ["explore_pooling", "--across", "opus,sonnet"])
    explore_pooling.main()
    out = json.loads((tmp_path / "out" / "explore-pooling-across-opus+sonnet-k3.json").read_text())
    assert out["questions"] == 30 and out["draws_per_question"] == [6] and out["exploratory"]
    with pytest.raises(SystemExit, match="never overwritten"):
        explore_pooling.main()
    monkeypatch.setattr(sys, "argv", ["explore_pooling", "opus", "--k", "3"])
    explore_pooling.main()
    assert (tmp_path / "out" / "explore-pooling-opus-k3.json").exists()
