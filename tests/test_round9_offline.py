"""Offline tests for round 9 (benchmarks/PLAN-technique-screen.md): the prompt arms
(prompts_r9.py, PROMPT_ARM in ckai_bot.py, --arm in backtest/run.py) and round9.py's
dates, split and scoring. No network, no model calls."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ckai_bot  # noqa: E402
import main  # noqa: E402
import prompts_r9  # noqa: E402
from forecasting_tools import (  # noqa: E402
    BinaryQuestion,
    GeneralLlm,
    MultipleChoiceQuestion,
    NumericQuestion,
)

COMMON = dict(background_info="Background.", resolution_criteria="Criteria.", fine_print="",
              page_url="https://example.test/q")


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for var in ("CI", "GITHUB_ACTIONS", "WIKI_RESEARCH", "WIKI_HELPER_MODEL", "PROMPT_ARM", "PROMPT_VERSION",
                "PROMPT_EVIDENCE", "REASONING_EFFORT", "PREDICTIONS_PER_QUESTION", "FORECASTER_MAX_TOKENS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test-not-a-real-key")
    monkeypatch.setenv("FORECASTER_MODELS", "openrouter/test/model-a")
    monkeypatch.setenv("RESEARCHER_MODEL", "no_research")
    monkeypatch.setenv("SUMMARIZER_MODEL", "openrouter/test/summarizer")
    monkeypatch.setenv("PARSER_MODEL", "openrouter/test/parser")


def numeric_q(**kw):
    base = dict(question_text="What will X be?", upper_bound=120.0, lower_bound=80.0, open_upper_bound=True,
                open_lower_bound=True, unit_of_measure="index points", zero_point=None)
    base.update(kw)
    return NumericQuestion(**COMMON, **base)


def mc_q():
    return MultipleChoiceQuestion(**COMMON, question_text="Which range?", options=["below 1", "1 to 2", "2 to 3",
                                                                                   "3 or above"])


def template_prompt(kind: str, question, monkeypatch) -> str:
    """The template's own prompt for this question, captured before any arm."""
    bot = ckai_bot.build_bot(publish=False, forecaster_models=["openrouter/test/model-a"])
    hook = {"numeric": "_numeric_prompt_to_forecast", "multiple_choice": "_multiple_choice_prompt_to_forecast",
            "binary": "_binary_prompt_to_forecast"}[kind]
    run = {"numeric": "_run_forecast_on_numeric", "multiple_choice": "_run_forecast_on_multiple_choice",
           "binary": "_run_forecast_on_binary"}[kind]

    async def capture(self, question, prompt):
        return prompt

    monkeypatch.setattr(ckai_bot.CkaiBot, hook, capture)
    return asyncio.run(getattr(main.FallTemplateBot2026, run)(bot, question, "Research text."))


# ---- prompts_r9.apply on the template's real prompts ------------------------------------


def test_template_arm_changes_nothing(monkeypatch):
    p = template_prompt("numeric", numeric_q(), monkeypatch)
    assert prompts_r9.apply("template", "numeric", p, numeric_q()) == p


def test_num11_asks_for_eleven_percentiles(monkeypatch):
    p = template_prompt("numeric", numeric_q(), monkeypatch)
    new = prompts_r9.apply("num11", "numeric", p, numeric_q())
    for level in (1, 5, 10, 20, 30, 50, 70, 80, 90, 95, 99):
        assert f"Percentile {level}: XX" in new
    assert "Percentile 40: XX" not in new and "Percentile 60: XX" not in new
    assert new.replace(prompts_r9.NUMERIC_ANSWER_11, prompts_r9.NUMERIC_ANSWER_6) == p


def test_num_oob_asks_for_out_of_range_probabilities(monkeypatch):
    q = numeric_q()
    p = template_prompt("numeric", q, monkeypatch)
    new = prompts_r9.apply("num-oob", "numeric", p, q)
    assert "below 80 index points" in new and "above 120 index points" in new
    assert new.index("(g) The probability") < new.index(prompts_r9.NUMERIC_LAST)
    assert len(new) > len(p)


@pytest.mark.parametrize(("upper_open", "lower_open"), [(True, True), (True, False), (False, True), (False, False)])
def test_num_neutral_replaces_each_open_bound_sentence(monkeypatch, upper_open, lower_open):
    q = numeric_q(open_upper_bound=upper_open, open_lower_bound=lower_open)
    p = template_prompt("numeric", q, monkeypatch)
    new = prompts_r9.apply("num-neutral", "numeric", p, q)
    assert "question creator thinks" not in new
    assert ("goes up to 120" in new) == upper_open and ("starts at 80" in new) == lower_open
    assert ("can not be higher than 120" in new) == (not upper_open)


def test_num_logscore_adds_the_scoring_paragraph(monkeypatch):
    p = template_prompt("numeric", numeric_q(), monkeypatch)
    new = prompts_r9.apply("num-logscore", "numeric", p, numeric_q())
    assert prompts_r9.NUMERIC_SCORING in new and new.replace(prompts_r9.NUMERIC_SCORING + "\n\n", "") == p


def test_mc_arms(monkeypatch):
    p = template_prompt("multiple_choice", mc_q(), monkeypatch)
    noquo = prompts_r9.apply("mc-noquo", "multiple_choice", p, mc_q())
    assert "status quo outcome since" not in noquo and prompts_r9.MC_NO_STATUS_QUO in noquo
    assert "(b) The status quo outcome if nothing changed." in noquo  # only the weighting clause goes
    scored = prompts_r9.apply("mc-logscore", "multiple_choice", p, mc_q())
    assert prompts_r9.MC_SCORING in scored and scored.index(prompts_r9.MC_SCORING) < scored.index(prompts_r9.MC_LAST)


def test_arms_refuse_unknown_wrong_kind_and_missing_text():
    with pytest.raises(prompts_r9.ArmError, match="must be one of"):
        prompts_r9.apply("num12", "numeric", "x", None)
    with pytest.raises(prompts_r9.ArmError, match="for numeric questions"):
        prompts_r9.apply("num11", "multiple_choice", "x", None)
    with pytest.raises(prompts_r9.ArmError, match="found it 0 times"):
        prompts_r9.apply("num11", "numeric", "a prompt without the answer block", numeric_q())
    with pytest.raises(prompts_r9.ArmError, match="replaced 0 bound sentences"):
        prompts_r9.apply("num-neutral", "numeric", "no bound sentences here", numeric_q())


# ---- the bot applies PROMPT_ARM ------------------------------------------------------


def test_prompt_arm_setting(monkeypatch):
    assert ckai_bot.prompt_arm() == "template"
    monkeypatch.setenv("PROMPT_ARM", "NUM11")
    assert ckai_bot.prompt_arm() == "num11"
    monkeypatch.setenv("PROMPT_ARM", "nope")
    with pytest.raises(ValueError, match="PROMPT_ARM"):
        ckai_bot.prompt_arm()


def test_bot_sends_the_arms_prompt_to_the_forecaster(monkeypatch):
    seen = []

    async def invoke(self, prompt, *args, **kwargs):
        seen.append(prompt)
        raise RuntimeError("stop after the forecaster call")

    monkeypatch.setattr(GeneralLlm, "invoke", invoke)
    monkeypatch.setenv("PROMPT_ARM", "num-logscore")
    bot = ckai_bot.build_bot(publish=False, forecaster_models=["openrouter/test/model-a"])
    with pytest.raises(RuntimeError, match="stop after"):
        asyncio.run(bot._run_forecast_on_numeric(numeric_q(), "Research."))
    assert prompts_r9.NUMERIC_SCORING in seen[0]


def test_bot_with_a_numeric_arm_refuses_a_multiple_choice_question(monkeypatch):
    monkeypatch.setenv("PROMPT_ARM", "num11")
    bot = ckai_bot.build_bot(publish=False, forecaster_models=["openrouter/test/model-a"])
    with pytest.raises(prompts_r9.ArmError, match="for numeric questions"):
        asyncio.run(bot._run_forecast_on_multiple_choice(mc_q(), "Research."))


# ---- run.py: --arm in the launch record and resume check ----------------------------


def test_resume_refuses_a_changed_arm():
    from backtest import run

    first = "prompt_arm: num11\nprompts_r9_sha256: x\n"
    args = argparse.Namespace(forecaster=run.FORECASTER, effort=run.DEFAULT_EFFORT, prompt="template",
                              evidence=False, reverse=False, data_block=None, arm="num-oob")
    assert "--arm differs" in run.check_resume_settings(first, args)
    args.arm = "num11"
    assert "prompts_r9.py changed" in run.check_resume_settings(first, args)
    old = argparse.Namespace(forecaster=run.FORECASTER, effort=run.DEFAULT_EFFORT, prompt="template",
                             evidence=False, reverse=False, data_block=None)  # pre-round-9 batches
    assert run.check_resume_settings("", old) is None


# ---- round9.py ------------------------------------------------------------------------


def test_dates_and_split():
    from backtest import round9

    assert len(round9.T_DATES) == 40
    assert all(d.weekday() != 2 for d in round9.T_DATES)  # no Wednesdays (round 7's)
    assert round9.T_DATES[0] == date(2026, 8, 3) and round9.T_DATES[-1] == date(2026, 10, 9)
    assert [round9.split_of(d) for d in (date(2026, 8, 3), date(2026, 8, 10), date(2026, 8, 17))] == [
        "screen", "confirm", "screen"]
    assert sum(round9.split_of(d) == "screen" for d in round9.T_DATES) == 20
    assert round9.RESOLVE_FROM == date(2026, 11, 23)
    assert round9.r9_id("abc", "numeric") != round9.r9_id("abc", "mc") == round9.r9_id("abc", "mc")


def test_walk_takes_three_then_one_backup_with_family_cap():
    from backtest import round9

    cands = [{"key": f"s{i}", "family": "f" if i < 5 else f"g{i}", "ok": i != 1} for i in range(9)]
    prim, back = round9.walk(cands)
    assert [c["key"] for c in prim] == ["s0", "s2", "s3"] and [c["key"] for c in back] == ["s5"]


def test_pooling():
    from backtest import round9

    rows = [{"cdf_submitted": [0.1, 0.5, 0.9]}, {"cdf_submitted": [0.2, 0.6, 0.95]}, {"cdf_submitted": [0.3, 0.4, 0.8]}]
    assert round9.pooled_cdf(rows) == [0.2, 0.5, 0.9]
    assert round9.pooled_cdf(rows, "mean") == pytest.approx([0.2, 0.5, 0.8833333])
    opts = ["a", "b"]
    mc = [{"options": {"a": 0.6, "b": 0.4}}, {"options": {"a": 0.8, "b": 0.2}}]
    assert round9.pooled_probs(mc, opts) == pytest.approx([0.7, 0.3])


def test_compare_pairs_arms_with_the_control_by_date_cluster(monkeypatch, tmp_path):
    from backtest import round9, score

    monkeypatch.setattr(score, "RUNS", tmp_path / "runs")
    qs = []
    for i, day in enumerate(["2026-08-03", "2026-08-04", "2026-08-06", "2026-08-07"]):
        for j in range(2):
            qs.append({"id": f"q{i}{j}", "question_type": "multiple_choice", "role": "primary", "split": "screen",
                       "cluster": day, "options": ["a", "b", "c", "d"], "outcome": 0})
    qs.append({**qs[0], "id": "conf", "split": "confirm"})
    outcomes = tmp_path / "outcomes.json"
    outcomes.write_text(json.dumps({"questions": qs}))

    def batch(name, p_true):
        d = tmp_path / "runs" / name
        d.mkdir(parents=True)
        rows = [{"id": q["id"], "k": 0, "prediction": p_true,
                 "options": {"a": p_true, "b": (1 - p_true) / 3, "c": (1 - p_true) / 3, "d": (1 - p_true) / 3}}
                for q in qs]
        (d / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    batch("ctl", 0.25)
    batch("better", 0.5)
    res = round9.compare("multiple_choice", "screen", "ctl", ["better"], outcomes=outcomes)
    arm = res["arms"]["better"]
    assert arm["items"] == 8 and arm["clusters"] == 4 and arm["missing"] == 0
    assert arm["mean_gain"] == pytest.approx(50.0)  # log(0.5*4)/log(4)*100 - 0
    assert arm["lower80_one_sided"] == pytest.approx(50.0)
