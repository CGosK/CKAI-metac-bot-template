"""Offline tests for round 9b (benchmarks/PLAN-round9-confirm2.md): numeric_tails.py, the live settings
NUMERIC_PERCENTILES and NUMERIC_TAIL_FLOOR in ckai_bot.py, and backtest/round9b.py's dates and scoring path.
No network, no model calls."""

from __future__ import annotations

import asyncio
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ckai_bot  # noqa: E402
import numeric_tails  # noqa: E402
import prompts_r9  # noqa: E402
from forecasting_tools import DiscreteQuestion, GeneralLlm, NumericQuestion, Percentile  # noqa: E402
from forecasting_tools.data_models.numeric_report import NumericDistribution  # noqa: E402

COMMON = dict(background_info="B.", resolution_criteria="C.", fine_print="", page_url="https://example.test/n")


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for var in ("CI", "GITHUB_ACTIONS", "WIKI_RESEARCH", "WIKI_HELPER_MODEL", "PROMPT_ARM", "PROMPT_VERSION",
                "PROMPT_EVIDENCE", "REASONING_EFFORT", "PREDICTIONS_PER_QUESTION", "FORECASTER_MAX_TOKENS",
                "NUMERIC_PERCENTILES", "NUMERIC_TAIL_FLOOR", "BINARY_POOL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test-not-a-real-key")
    monkeypatch.setenv("FORECASTER_MODELS", "openrouter/test/model-a")
    monkeypatch.setenv("RESEARCHER_MODEL", "no_research")
    monkeypatch.setenv("SUMMARIZER_MODEL", "openrouter/test/summarizer")
    monkeypatch.setenv("PARSER_MODEL", "openrouter/test/parser")


def numeric_q(**kw):
    base = dict(question_text="What will X be?", upper_bound=120.0, lower_bound=80.0, open_upper_bound=True,
                open_lower_bound=True, unit_of_measure="points", zero_point=None)
    base.update(kw)
    return NumericQuestion(**COMMON, **base)


def dist(q, levels, values):
    return NumericDistribution.from_question([Percentile(percentile=l / 100, value=v) for l, v in zip(levels, values)], q)


NUM11 = [1, 5, 10, 20, 30, 50, 70, 80, 90, 95, 99]
SHARP = [82, 88, 92, 96, 98, 100, 102, 104, 108, 112, 118]  # p1 and p99 inside the range: thin tails


# ---- numeric_tails ---------------------------------------------------------------------------------


def test_floor_cdf_raises_thin_tails_and_rescales_the_inside():
    cdf = [0.01, 0.2, 0.5, 0.8, 0.995]  # 1% below, 0.5% above
    out = numeric_tails.floor_cdf(cdf, 0.03, True, True)
    pmf = [out[0], *(b - a for a, b in zip(out, out[1:])), 1 - out[-1]]
    assert pmf[0] == pytest.approx(0.03) and pmf[-1] == pytest.approx(0.03)
    assert sum(pmf) == pytest.approx(1.0)
    inner_old = [0.19, 0.3, 0.3, 0.195]
    ratio = [new / old for new, old in zip(pmf[1:-1], inner_old)]
    assert max(ratio) == pytest.approx(min(ratio))  # proportional rescale


def test_floor_cdf_leaves_met_floors_and_closed_bounds_alone():
    cdf = [0.06, 0.3, 0.7, 0.93]
    assert numeric_tails.floor_cdf(cdf, 0.03, True, True) == cdf
    thin = [0.0, 0.3, 0.7, 1.0]
    assert numeric_tails.floor_cdf(thin, 0.03, False, False) == thin
    half = numeric_tails.floor_cdf([0.0, 0.3, 0.7, 0.99], 0.03, False, True)
    assert half[0] == 0.0 and 1 - half[-1] == pytest.approx(0.03)
    for bad in (-0.01, 0.5, 1):
        with pytest.raises(ValueError):
            numeric_tails.floor_cdf(cdf, bad, True, True)


def test_apply_floor_survives_the_library_standardisation():
    q = numeric_q()
    sharp = dist(q, NUM11, SHARP)
    before = numeric_tails.tail_mass(sharp)
    assert max(before) < 0.03
    floored = numeric_tails.apply_floor(sharp, q, 0.03)
    below, above = numeric_tails.tail_mass(floored)
    assert below >= 0.988 * 0.03 + 0.001 - 1e-6 and above >= 0.988 * 0.03 + 0.001 - 1e-6


def test_apply_floor_keeps_the_pooled_forecast_when_the_floored_one_has_no_cdf(monkeypatch):
    """from_question can accept a floored CDF that get_cdf() then rejects; publishing would have failed."""
    from forecasting_tools import NumericDistribution

    q = numeric_q()
    sharp = dist(q, NUM11, SHARP)
    real = NumericDistribution.get_cdf

    def only_the_pooled_one(self):
        if self is not sharp:
            raise ValueError("no usable CDF")
        return real(self)

    monkeypatch.setattr(NumericDistribution, "get_cdf", only_the_pooled_one)
    assert numeric_tails.apply_floor(sharp, q, 0.03) is sharp


def test_apply_floor_never_changes_a_template_forecast():
    q = numeric_q()
    template = dist(q, [10, 20, 40, 60, 80, 90], [90, 94, 98, 102, 106, 110])
    assert min(numeric_tails.tail_mass(template)) >= 0.05
    assert numeric_tails.apply_floor(template, q, 0.03) is template
    assert numeric_tails.apply_floor(template, q, 0.0) is template


# ---- live settings -----------------------------------------------------------------------------------


def test_settings_parse_and_refuse(monkeypatch):
    assert ckai_bot.numeric_percentiles() == 6 and ckai_bot.numeric_tail_floor() == 0.0
    monkeypatch.setenv("NUMERIC_PERCENTILES", "11")
    monkeypatch.setenv("NUMERIC_TAIL_FLOOR", "0.03")
    assert ckai_bot.numeric_percentiles() == 11 and ckai_bot.numeric_tail_floor() == 0.03
    for var, bad in (("NUMERIC_PERCENTILES", "9"), ("NUMERIC_TAIL_FLOOR", "0.3"), ("NUMERIC_TAIL_FLOOR", "x")):
        monkeypatch.setenv(var, bad)
        with pytest.raises(ValueError, match=var):
            (ckai_bot.numeric_percentiles if var == "NUMERIC_PERCENTILES" else ckai_bot.numeric_tail_floor)()
        monkeypatch.setenv(var, "11" if var == "NUMERIC_PERCENTILES" else "0.03")


def forecaster_prompt(monkeypatch, question):
    seen = []

    async def invoke(self, prompt, *args, **kwargs):
        seen.append(prompt)
        raise RuntimeError("stop")

    monkeypatch.setattr(GeneralLlm, "invoke", invoke)
    bot = ckai_bot.build_bot(publish=False, forecaster_models=["openrouter/test/model-a"])
    with pytest.raises(RuntimeError, match="stop"):
        asyncio.run(bot._run_forecast_on_numeric(question, "Research."))
    return seen[0]


def test_eleven_percentiles_setting_equals_the_num11_arm(monkeypatch):
    q = numeric_q()
    template = forecaster_prompt(monkeypatch, q)
    monkeypatch.setenv("NUMERIC_PERCENTILES", "11")
    setting = forecaster_prompt(monkeypatch, q)
    assert setting == prompts_r9.apply("num11", "numeric", template, q) != template
    monkeypatch.setenv("PROMPT_ARM", "num11")  # the arm and the setting together: applied once
    assert forecaster_prompt(monkeypatch, q) == setting


def test_eleven_percentiles_setting_leaves_discrete_questions_alone(monkeypatch):
    dq = DiscreteQuestion(**COMMON, question_text="How many?", upper_bound=10.5, lower_bound=-0.5,
                          open_upper_bound=True, open_lower_bound=False, unit_of_measure="events", zero_point=None,
                          cdf_size=12)
    template = forecaster_prompt(monkeypatch, dq)
    monkeypatch.setenv("NUMERIC_PERCENTILES", "11")
    assert forecaster_prompt(monkeypatch, dq) == template


def test_tail_floor_setting_applies_after_pooling_on_continuous_questions_only(monkeypatch):
    q = numeric_q()
    preds = [dist(q, NUM11, SHARP), dist(q, NUM11, [v + 1 for v in SHARP])]
    bot = ckai_bot.build_bot(publish=False, forecaster_models=["openrouter/test/model-a"])
    plain = asyncio.run(bot._aggregate_predictions(preds, q))
    monkeypatch.setenv("NUMERIC_TAIL_FLOOR", "0.03")
    bot = ckai_bot.build_bot(publish=False, forecaster_models=["openrouter/test/model-a"])
    floored = asyncio.run(bot._aggregate_predictions(preds, q))
    assert max(numeric_tails.tail_mass(plain)) < 0.03 <= min(numeric_tails.tail_mass(floored)) + 0.001
    assert [p.percentile for p in floored.get_cdf()] == [
        p.percentile for p in numeric_tails.apply_floor(plain, q, 0.03).get_cdf()]


# ---- round9b ---------------------------------------------------------------------------------------------


def test_fresh_dates_and_horizons():
    import json

    from backtest import round9, round9b

    assert len(round9b.T_DATES) == 12 and all(d.weekday() != 2 for d in round9b.T_DATES)
    assert round9b.T_DATES[0] == date(2026, 10, 12) and round9b.T_DATES[-1] == date(2026, 10, 30)
    assert not set(round9b.T_DATES) & set(round9.T_DATES)
    r7 = ROOT / "backtest" / "data" / "round7-numeric.json"
    if r7.exists():  # local data (gitignored): round 7's T dates are Wednesdays
        assert not {q["cluster"] for q in json.loads(r7.read_text())["questions"]} & {d.isoformat() for d in round9b.T_DATES}
    assert all(round9b.horizons_for(d) == (30,) for d in round9b.T_DATES)
    assert round9b.PER == 18 and len(round9b.T_DATES) * round9b.PER == 216
    items = [{"resolution_date": "2026-11-17", "frequency": "daily"}, {"resolution_date": "2026-11-15", "frequency": "weekly"}]
    assert round9b.resolve_from(items) == date(2026, 11, 30)


def test_live_cdf_is_the_bots_pooling_then_floor():
    from backtest import round9b

    q = numeric_q()
    item = {"id": "x", "question": "What?", "upper_bound": 120.0, "lower_bound": 80.0, "units": "points"}
    d1, d2, d3 = (dist(q, NUM11, [v + s for v in SHARP]) for s in (0, 1, -1))
    rows = [{"cdf": [p.percentile for p in d.get_cdf()]} for d in (d1, d2, d3)]
    bot = ckai_bot.build_bot(publish=False, forecaster_models=["openrouter/test/model-a"])
    pooled = asyncio.run(bot._aggregate_predictions([d1, d2, d3], q))
    want = [p.percentile for p in numeric_tails.apply_floor(pooled, q, 0.03).get_cdf()]
    got = round9b.live_cdf(item, rows, 0.03)
    assert got == pytest.approx(want, abs=1e-12)


# ---- review fixes: edges and conditional branches -------------------------------------------------------

Z11 = [-2.326, -1.645, -1.282, -0.842, -0.524, 0.0, 0.524, 0.842, 1.282, 1.645, 2.326]


def normal(q, centre, sd):
    return dist(q, NUM11, [centre + sd * z for z in Z11])


@pytest.mark.parametrize(("centre", "sd"), [(122, 1.0), (123, 1.0), (130, 3.0), (126, 0.5)])
def test_floor_never_crashes_when_the_mass_is_beyond_a_bound(monkeypatch, centre, sd):
    q = numeric_q()
    monkeypatch.setenv("NUMERIC_TAIL_FLOOR", "0.03")
    bot = ckai_bot.build_bot(publish=False, forecaster_models=["openrouter/test/model-a"])
    result = asyncio.run(bot._aggregate_predictions([normal(q, centre, sd)] * 3, q))
    below, above = numeric_tails.tail_mass(result)
    assert above > 0.5 and below >= 0  # submitted, not an error


def test_floor_skips_when_too_little_would_be_left_inside():
    cdf = [0.001, 0.002, 0.003, 0.012]  # 98.8% above the range
    assert numeric_tails.floor_cdf(cdf, 0.03, True, True) == cdf


def test_conditional_numeric_branches_get_the_floor(monkeypatch):
    from forecasting_tools import BinaryQuestion, ConditionalQuestion
    from forecasting_tools.data_models.conditional_models import ConditionalPrediction, PredictionAffirmed

    q = numeric_q()
    parent = BinaryQuestion(**COMMON, question_text="Parent?")
    cq = ConditionalQuestion(**COMMON, question_text="If parent, then?", parent=parent, child=numeric_q(),
                             question_yes=numeric_q(), question_no=numeric_q())
    sharp = normal(q, 100, 1.0)
    preds = [ConditionalPrediction(parent=PredictionAffirmed(), child=PredictionAffirmed(), prediction_yes=sharp,
                                   prediction_no=sharp)] * 3
    plain_bot = ckai_bot.build_bot(publish=False, forecaster_models=["openrouter/test/model-a"])
    plain = asyncio.run(plain_bot._aggregate_predictions(preds, cq))
    monkeypatch.setenv("NUMERIC_TAIL_FLOOR", "0.03")
    bot = ckai_bot.build_bot(publish=False, forecaster_models=["openrouter/test/model-a"])
    floored = asyncio.run(bot._aggregate_predictions(preds, cq))
    assert max(numeric_tails.tail_mass(plain.prediction_yes)) < 0.03
    for branch in (floored.prediction_yes, floored.prediction_no):
        assert min(numeric_tails.tail_mass(branch)) >= 0.988 * 0.03 + 0.001 - 1e-6
    assert isinstance(floored.child, PredictionAffirmed)


def test_unset_floor_returns_the_librarys_aggregate_object(monkeypatch):
    q = numeric_q()
    preds = [normal(q, 100, 1.0)] * 3
    bot = ckai_bot.build_bot(publish=False, forecaster_models=["openrouter/test/model-a"])
    from forecasting_tools.forecast_bots.forecast_bot import ForecastBot

    lib = asyncio.run(ForecastBot._aggregate_predictions(bot, preds, q))
    ours = asyncio.run(bot._aggregate_predictions(preds, q))
    assert [p.percentile for p in ours.get_cdf()] == [p.percentile for p in lib.get_cdf()]
