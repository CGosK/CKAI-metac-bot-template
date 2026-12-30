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
    return asyncio.run(getattr(main.SpringTemplateBot2027, run)(bot, question, "Research text."))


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
    assert "below 80.0 index points" in new and "above 120.0 index points" in new  # as main.py writes bounds
    assert new.index("(g) The probability") < new.index(prompts_r9.NUMERIC_LAST)
    step = new[: new.index(prompts_r9.NUMERIC_LAST)].rsplit("Before your final answer you also write:", 1)[1]
    assert new.replace("Before your final answer you also write:" + step, "") == p  # nothing else changed


@pytest.mark.parametrize(("upper_open", "lower_open"), [(True, True), (True, False), (False, True), (False, False)])
def test_num_neutral_replaces_each_open_bound_sentence(monkeypatch, upper_open, lower_open):
    q = numeric_q(open_upper_bound=upper_open, open_lower_bound=lower_open)
    p = template_prompt("numeric", q, monkeypatch)
    new = prompts_r9.apply("num-neutral", "numeric", p, q)
    assert "question creator thinks" not in new
    assert ("goes up to 120" in new) == upper_open and ("starts at 80" in new) == lower_open
    assert ("can not be higher than 120" in new) == (not upper_open)
    back = new.replace("The range shown for this question goes up to 120.0 index points; the outcome may be above it.",
                       "The question creator thinks the number is likely not higher than 120.0 index points.")
    back = back.replace("The range shown for this question starts at 80.0 index points; the outcome may be below it.",
                        "The question creator thinks the number is likely not lower than 80.0 index points.")
    assert back == p  # only the bound sentences changed, blank lines kept


def test_num_logscore_adds_the_scoring_paragraph(monkeypatch):
    p = template_prompt("numeric", numeric_q(), monkeypatch)
    new = prompts_r9.apply("num-logscore", "numeric", p, numeric_q())
    assert prompts_r9.NUMERIC_SCORING in new and new.replace(prompts_r9.NUMERIC_SCORING + "\n\n", "") == p


def test_mc_arms(monkeypatch):
    p = template_prompt("multiple_choice", mc_q(), monkeypatch)
    noquo = prompts_r9.apply("mc-noquo", "multiple_choice", p, mc_q())
    assert "status quo outcome since" not in noquo and prompts_r9.MC_NO_STATUS_QUO in noquo
    assert "(b) The status quo outcome if nothing changed." in noquo  # only the weighting clause goes
    assert noquo.replace(prompts_r9.MC_NO_STATUS_QUO, prompts_r9.MC_STATUS_QUO) == p
    scored = prompts_r9.apply("mc-logscore", "multiple_choice", p, mc_q())
    assert prompts_r9.MC_SCORING in scored and scored.index(prompts_r9.MC_SCORING) < scored.index(prompts_r9.MC_LAST)
    assert scored.replace(prompts_r9.MC_SCORING + "\n\n", "") == p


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


LAUNCH = ("command: run\nforecaster: claude-cli/claude-opus-5-5\neffort: high\nquestions_sha256: abc\n"
          "data_block: off\nprompt_arm: {arm}\n")


def write_batch(root, name, qs, p_true, arm="template", skip=()):
    d = root / "runs" / name
    d.mkdir(parents=True)
    (d / "launch.txt").write_text(LAUNCH.format(arm=arm))
    rows = []
    for q in qs:
        if q["id"] in skip:
            continue
        p = p_true(q) if callable(p_true) else p_true
        rows.append({"id": q["id"], "k": 0, "prediction": p,
                     "options": {"a": p, "b": (1 - p) / 3, "c": (1 - p) / 3, "d": (1 - p) / 3}})
    (d / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def mc_items(days=("2026-08-03", "2026-08-04", "2026-08-06", "2026-08-07"), per=5):
    qs = [{"id": f"q{i}{j}", "question_type": "multiple_choice", "role": "primary", "split": "screen",
           "cluster": day, "options": ["a", "b", "c", "d"], "outcome": 0}
          for i, day in enumerate(days) for j in range(per)]
    return qs + [{**qs[0], "id": "conf", "split": "confirm"}, {**qs[0], "id": "bk", "role": "backup"}]


def test_compare_pairs_arms_with_the_control_by_date_cluster(monkeypatch, tmp_path):
    from backtest import round9, score

    monkeypatch.setattr(score, "RUNS", tmp_path / "runs")
    qs = mc_items()
    outcomes = tmp_path / "outcomes.json"
    outcomes.write_text(json.dumps({"questions": qs}))
    write_batch(tmp_path, "ctl", qs, 0.25)
    # the arm's gain varies by item, so the interval has width
    write_batch(tmp_path, "better", qs, lambda q: 0.4 + 0.01 * (sum(map(ord, q["id"])) % 13), "mc-noquo")
    res = round9.compare("multiple_choice", "screen", "ctl", ["better"], outcomes=outcomes)
    arm = res["arms"]["better"]
    assert res["items"] == 20 and arm["scored"] and arm["items"] == 20 and arm["clusters"] == 4
    assert arm["mean_gain"] == pytest.approx(arm["arm_mean"] - arm["control_mean"])
    assert arm["ci95"][0] < arm["mean_gain"] < arm["ci95"][1]
    assert arm["ci95"][0] < arm["lower80_one_sided"] < arm["mean_gain"]
    assert arm["brier"]["mean_gain"] > 0  # lower Brier for the arm


def test_compare_reports_missing_items_by_side_and_applies_the_failure_rule(monkeypatch, tmp_path):
    from backtest import round9, score

    monkeypatch.setattr(score, "RUNS", tmp_path / "runs")
    qs = mc_items(per=10)  # 40 screen items: one missing is 2.5%, three are 7.5%
    outcomes = tmp_path / "outcomes.json"
    outcomes.write_text(json.dumps({"questions": qs}))
    write_batch(tmp_path, "ctl", qs, 0.25, skip={"q00"})
    write_batch(tmp_path, "few", qs, 0.5, "mc-noquo", skip={"q11"})
    write_batch(tmp_path, "many", qs, 0.5, "mc-noquo", skip={"q11", "q12", "q13"})
    res = round9.compare("multiple_choice", "screen", "ctl", ["few", "many"], outcomes=outcomes)
    assert res["control_missing"] == ["q00"]
    few, many = res["arms"]["few"], res["arms"]["many"]
    assert few["arm_missing"] == ["q11"] and few["scored"] and few["items"] == 38
    assert many["scored"] is False and "parse failures 7.5%" in many["why"]


def test_compare_refuses_batches_that_dont_belong_together(monkeypatch, tmp_path):
    from backtest import round9, score

    monkeypatch.setattr(score, "RUNS", tmp_path / "runs")
    qs = mc_items()
    outcomes = tmp_path / "outcomes.json"
    outcomes.write_text(json.dumps({"questions": qs}))
    write_batch(tmp_path, "ctl", qs, 0.25, arm="mc-logscore")  # not a template control
    write_batch(tmp_path, "arm", qs, 0.5, "mc-noquo")
    d = tmp_path / "runs" / "other"
    write_batch(tmp_path, "other", qs, 0.5, "mc-noquo")
    (d / "launch.txt").write_text((d / "launch.txt").read_text().replace("data_block: off", "data_block: ours"))
    res = round9.compare("multiple_choice", "screen", "ctl", ["arm", "other"], outcomes=outcomes)
    assert res["arms"]["arm"]["scored"] is False and "not template" in res["arms"]["arm"]["why"]
    assert "data_block differs" in res["arms"]["other"]["why"]


def test_runner_refuses_round9_items_without_an_arm_and_skips_backups(monkeypatch, tmp_path):
    from backtest import run

    data = tmp_path / "r9.json"
    data.write_text(json.dumps({"round": 9, "sha256": "x", "dataset_commit": "c", "freeze_from": "2026-08-01",
                                "questions": mc_items()}))
    monkeypatch.setattr(sys, "argv", ["run.py", "--batch", "t", "--dataset", str(data)])
    monkeypatch.setattr(run, "block_metaculus", lambda: None)
    monkeypatch.setattr(run, "DATA_BLOCK_PLAN", run.DATA_BLOCK_PLAN)  # main() reassigns it; restore after
    monkeypatch.setattr(run, "QUESTIONS", run.QUESTIONS)
    with pytest.raises(SystemExit):
        run.main()


def test_resume_with_an_arm_and_a_data_block_checks_the_technique_plan_only(monkeypatch):
    from backtest import run

    monkeypatch.setattr(run, "DATA_BLOCK_PLAN", run.ROUND7_PLAN)  # an arm run on round-7 items

    first = (f"prompt_arm: num11\nprompts_r9_sha256: {run._sha256(run.ROOT / 'prompts_r9.py')}\n"
             f"plan_sha256: {run._sha256(run.TECHNIQUE_PLAN) if run.TECHNIQUE_PLAN.exists() else 'missing'}\n"
             f"data_block: off\ndata_research_sha256: {run._sha256(run.ROOT / 'data_research.py')}\n")
    args = argparse.Namespace(forecaster=run.FORECASTER, effort=run.DEFAULT_EFFORT, prompt="template",
                              evidence=False, reverse=False, data_block="off", arm="num11")
    if run.TECHNIQUE_PLAN.exists():
        assert run.check_resume_settings(first, args) is None


def test_compare_means_are_cluster_means_with_uneven_clusters(monkeypatch, tmp_path):
    from backtest import round9, score

    monkeypatch.setattr(score, "RUNS", tmp_path / "runs")
    qs = [q for q in mc_items(per=6) if not (q["cluster"] == "2026-08-03" and q["id"][-1] in "12345")]
    outcomes = tmp_path / "outcomes.json"
    outcomes.write_text(json.dumps({"questions": qs}))
    p = lambda q: 0.9 if q["cluster"] == "2026-08-03" else 0.3  # noqa: E731
    write_batch(tmp_path, "ctl", qs, 0.25)
    write_batch(tmp_path, "arm", qs, p, "mc-noquo")
    arm = round9.compare("multiple_choice", "screen", "ctl", ["arm"], outcomes=outcomes)["arms"]["arm"]
    per_cluster = [round9.sn.mc_baseline([v, (1 - v) / 3, (1 - v) / 3, (1 - v) / 3], 0) for v in (0.9, 0.3, 0.3, 0.3)]
    assert arm["arm_mean"] == pytest.approx(sum(per_cluster) / 4)  # one item in the first cluster, six in the others


# ---- binary arms: pre-mortem and research split ---------------------------------------

RESEARCH = (
    "Wikipedia articles as they stood on 2026-09-23:\n\n"
    "### A\nalpha text\n\n### B\nbeta text\n\n### C\ngamma text\n\n### D\ndelta text\n\n"
    "News items from Wikipedia's Current events portal, 2026-07-25 to 2026-09-23:\n"
    "- 2026-09-01: one\n- 2026-09-02: two\n- 2026-09-03: three\n"
)


def test_split_research_drops_a_different_third_per_draw():
    seen = []
    for k in range(3):
        out = prompts_r9.split_research(RESEARCH, k)
        arts = [a for a in "ABCD" if f"### {a}\n" in out]
        items = [w for w in ("one", "two", "three") if f": {w}" in out]
        seen.append((arts, items))
        assert out.startswith("Wikipedia articles as they stood on 2026-09-23:")
        assert "News items from Wikipedia's Current events portal" in out
    assert seen == [(["B", "C"], ["two", "three"]), (["A", "C", "D"], ["one", "three"]),
                    (["A", "B", "D"], ["one", "two"])]


def test_split_research_keeps_a_single_article_and_other_text():
    one = "Wikipedia articles as they stood on 2026-09-23:\n\n### Only\ntext\n"
    assert prompts_r9.split_research(one, 0) == one
    assert prompts_r9.split_research("No articles were found.", 1) == "No articles were found."
    assert prompts_r9.split_research("", 2) == ""


def test_premortem_makes_a_second_call_that_sees_the_first(monkeypatch):
    calls = []

    async def invoke(self, prompt, *args, **kwargs):
        calls.append(prompt)
        return "First take. Probability: 20%" if len(calls) == 1 else "On reflection. Probability: 30%"

    monkeypatch.setattr(GeneralLlm, "invoke", invoke)

    async def fake_structure(*args, **kwargs):
        from forecasting_tools.data_models.binary_report import BinaryPrediction

        return BinaryPrediction(prediction_in_decimal=0.3)

    monkeypatch.setattr(main, "structure_output", fake_structure)
    monkeypatch.setenv("PROMPT_ARM", "bin-premortem")
    bot = ckai_bot.build_bot(publish=False, forecaster_models=["openrouter/test/model-a"])
    q = BinaryQuestion(**COMMON, question_text="Will it happen?")
    result = asyncio.run(bot._run_forecast_on_binary(q, "Research."))
    assert len(calls) == 2
    assert calls[1].startswith(calls[0].rstrip()) and "Your first answer:\nFirst take. Probability: 20%" in calls[1]
    assert calls[1].rstrip().endswith('"Probability: ZZ%", 0-100')
    assert result.prediction_value == pytest.approx(0.3)


def test_binary_arms_leave_the_prompt_alone(monkeypatch):
    p = template_prompt("binary", BinaryQuestion(**COMMON, question_text="Will it?"), monkeypatch)
    for arm in ("bin-premortem", "bin-split"):
        assert prompts_r9.apply(arm, "binary", p, None) == p


# ---- binary split and scoring ----------------------------------------------------------


def binary_questions():
    qs = []
    for c in range(8):
        for j in range(3):
            qs.append({"id": f"b{c}{j}", "group": f"g{c}", "resolution_date": f"2026-09-{10 + c}",
                       "source": "polymarket" if c % 2 else "metaculus", "outcome": "1" if j else "0"})
    return qs


def test_binary_split_keeps_clusters_whole_and_balances_sources():
    from backtest import round9

    qs = binary_questions()
    split = round9.binary_split(qs)
    assert sorted(split["screen"] + split["confirm"]) == sorted(q["id"] for q in qs)
    for c in range(8):
        ids = {f"b{c}{j}" for j in range(3)}
        assert ids <= set(split["screen"]) or ids <= set(split["confirm"])  # whole clusters
    for src in ("polymarket", "metaculus"):
        assert split["counts"]["screen"][src] == split["counts"]["confirm"][src] == 6
    assert round9.binary_split(qs)["sha256"] == split["sha256"]


def test_compare_binary_sign_and_pooling(monkeypatch, tmp_path):
    from backtest import round9, score

    qs = binary_questions()
    monkeypatch.setattr(score, "RUNS", tmp_path / "runs")
    data = tmp_path / "questions.json"
    data.write_text(json.dumps({"questions": qs}))
    monkeypatch.setattr(score, "QUESTIONS", data)
    split = tmp_path / "split.json"
    split.write_text(json.dumps(round9.binary_split(qs)))
    launches = {"ctl": "command: run.py --batch ctl --research wikipedia\nforecaster: f\nresearch: wikipedia\n"
                        "questions_sha256: s\n",  # predates round 3: no effort line (ran at high)
                "arm": "command: run.py --batch arm --research joined --sources ctl --arm bin-split\nforecaster: f\n"
                       "research: joined\neffort: high (forecaster, claude --effort)\nquestions_sha256: s\n"}

    def batch(name, probs_for):
        d = tmp_path / "runs" / name
        d.mkdir(parents=True)
        (d / "launch.txt").write_text(launches[name])
        rows = [{"id": q["id"], "k": k, "prediction": p} for q in qs for k, p in enumerate(probs_for(q))]
        (d / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    # control: 0.5 always; arm: closer to the outcome, varying by cluster; median of 3 draws
    batch("ctl", lambda q: [0.5, 0.5, 0.5])
    batch("arm", lambda q: [0.6 + 0.02 * int(q["id"][1]), 0.0, 0.99] if q["outcome"] == "1"
          else [0.4 - 0.02 * int(q["id"][1]), 0.01, 1.0])
    res = round9.compare_binary("ctl", "arm", "screen", 1, 3, split_file=split)
    assert res["scored"] and res["used"] == 12 and res["clusters"] == 4
    assert res["log"]["mean_gain"] > 0 and res["brier"]["mean_gain"] > 0  # the better arm gains
    (tmp_path / "runs" / "arm" / "launch.txt").write_text(launches["arm"].replace("--sources ctl", "--sources other"))
    refused = round9.compare_binary("ctl", "arm", "screen", 1, 3, split_file=split)
    assert refused["scored"] is False and "doesn't reuse ctl's stored research" in refused["why"]


def test_binary_split_balances_mixed_source_clusters():
    from backtest import round9

    qs = []
    for c in range(10):  # every cluster mixes sources, unevenly
        for j in range(6):
            src = "polymarket" if j < 3 + c % 3 else ("metaculus" if j % 2 else "manifold")
            qs.append({"id": f"m{c}{j}", "group": f"g{c}", "resolution_date": f"2026-10-{10 + c}", "source": src,
                       "outcome": "0"})
    split = round9.binary_split(qs)
    total = {src: sum(q["source"] == src for q in qs) for src in ("polymarket", "metaculus", "manifold")}
    for src, n in total.items():
        assert split["counts"]["screen"][src] + split["counts"]["confirm"][src] == n  # counts are real
        assert abs(split["counts"]["screen"][src] - split["counts"]["confirm"][src]) <= 3


def test_split_research_wraps_k():
    assert prompts_r9.split_research(RESEARCH, 3) == prompts_r9.split_research(RESEARCH, 0)


def test_premortem_keeps_the_first_answer_after_the_parsed_one(monkeypatch):
    calls = []

    async def invoke(self, prompt, *args, **kwargs):
        calls.append(prompt)
        return "First take. Probability: 20%" if len(calls) == 1 else "Second take. Probability: 30%"

    async def fake_structure(text, *args, **kwargs):
        from forecasting_tools.data_models.binary_report import BinaryPrediction

        assert "First take" not in text  # the parser sees only the second answer
        return BinaryPrediction(prediction_in_decimal=0.3)

    monkeypatch.setattr(GeneralLlm, "invoke", invoke)
    monkeypatch.setattr(main, "structure_output", fake_structure)
    monkeypatch.setenv("PROMPT_ARM", "bin-premortem")
    bot = ckai_bot.build_bot(publish=False, forecaster_models=["openrouter/test/model-a"])
    result = asyncio.run(bot._run_forecast_on_binary(BinaryQuestion(**COMMON, question_text="Will it?"), "R."))
    assert result.reasoning.index("Second take") < result.reasoning.index(prompts_r9.FIRST_ANSWER_MARK)
    assert "First take. Probability: 20%" in result.reasoning


@pytest.mark.parametrize(("key", "message"), [("Screen", "has no list under"), ("sha256", "has no list under"),
                                              ("empty", "selects no questions")])
def test_subset_errors(monkeypatch, tmp_path, capsys, key, message):
    from backtest import run

    data = tmp_path / "q.json"
    data.write_text(json.dumps({"sha256": "x", "dataset_commit": "c", "freeze_from": "2026-08-01",
                                "questions": [{"id": "a", "freeze_datetime": "2026-08-06T00:00:00+00:00"}]}))
    subset = tmp_path / "split.json"
    subset.write_text(json.dumps({"screen": ["a"], "empty": ["zz"], "sha256": "abc"}))
    monkeypatch.setattr(sys, "argv", ["run.py", "--batch", "t", "--dataset", str(data), "--subset", f"{subset}:{key}"])
    monkeypatch.setattr(run, "block_metaculus", lambda: None)
    monkeypatch.setattr(run, "QUESTIONS", run.QUESTIONS)
    monkeypatch.setattr(run, "RUNS", tmp_path / "runs")
    with pytest.raises(SystemExit):
        run.main()
    assert message in capsys.readouterr().err
    assert not (tmp_path / "runs" / "t").exists()
