"""
Offline tests of the three fixes from the project 32979 dry run (benchmarks/PLAN-dryrun-fixes.md, local):
G3 (forecasts reaching past the range) and G4 (date forecasts before today) in numeric_guards.py and
CkaiBot, Wikipedia's currency and number templates in wiki_research.py, and draws keyed by question.
No model or network calls.

Run with:  uv run --with pytest python -m pytest tests -q
"""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from test_numeric_guards_offline import (  # noqa: F401  (env is an autouse fixture)
    COMMON,
    LEVELS,
    Capture,
    discrete_q,
    env,
    fake_reasoning,
    make_bot,
    numeric_q,
    pct,
    percentile_text,
)

import ckai_bot  # noqa: E402
import main  # noqa: E402
import numeric_guards as ng  # noqa: E402
import wiki_research  # noqa: E402
from forecasting_tools import DatePercentile, DateQuestion, NumericDistribution, NumericQuestion, Percentile  # noqa: E402

SHAPES = json.loads((Path(__file__).parent / "fixtures" / "dryrun_32979_shapes.json").read_text())["questions"]


def utc(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, timezone.utc)


def question_from(shape):
    common = dict(**COMMON, question_text="Q?", page_url=f"https://example.test/{shape['question_id']}",
                  id_of_question=shape["question_id"], open_upper_bound=shape["open_upper_bound"],
                  open_lower_bound=shape["open_lower_bound"])
    if shape["type"] == "DateQuestion":
        return DateQuestion(**common, upper_bound=utc(shape["range_max"]), lower_bound=utc(shape["range_min"]))
    return NumericQuestion(**common, upper_bound=shape["range_max"], lower_bound=shape["range_min"],
                           zero_point=shape["zero_point"], unit_of_measure="", cdf_size=shape["cdf_size"])


def percentiles(draw):
    return [Percentile(percentile=p, value=v) for p, v in draw]


def old_rule_rejects(p, q) -> bool:
    """forecasting-tools 0.3.7's out-of-range rule, which lost these questions; 0.3.8 dropped it for open bounds."""
    return ng.outside_window([x.value for x in p], *ng._float_bounds(q))


def in_range_mass(dist) -> float:
    cdf = dist.get_cdf()
    return cdf[-1].percentile - cdf[0].percentile


def date_q(lower=datetime(2026, 3, 1), upper=datetime(2026, 12, 31), open_upper=True, open_lower=False):
    return DateQuestion(**COMMON, question_text="When?", page_url="https://example.test/date", id_of_question=7,
                        lower_bound=lower.replace(tzinfo=timezone.utc), upper_bound=upper.replace(tzinfo=timezone.utc),
                        open_upper_bound=open_upper, open_lower_bound=open_lower)


def date_text(days: list[str]) -> str:
    return "My reasoning.\n" + "\n".join(f"Percentile {int(p * 100)}: {d}" for p, d in zip(LEVELS, days))


def date_pcts(days: list[str]) -> list[DatePercentile]:
    return [DatePercentile(percentile=p, value=datetime.fromisoformat(d).replace(tzinfo=timezone.utc))
            for p, d in zip(LEVELS, days)]


# ---- G3 on the dry run's real shapes ----------------------------------------------------


def test_g3_rescues_both_lost_questions_on_every_draw():
    lost = [s for s in SHAPES if s["lost"]]
    assert sorted(s["question_id"] for s in lost) == [27552, 42673]
    for shape in lost:
        q = question_from(shape)
        for draw in shape["draws"]:
            p = percentiles(draw)
            assert old_rule_rejects(p, q)  # lost in dry run 1
            fit = ng.fit_to_bounds(p, q)
            assert fit.fitted, fit.note
            dist = NumericDistribution.from_question(fit.percentiles, q)
            assert len(dist.get_cdf()) == 201
            values = [x.value for x in fit.percentiles]
            levels = [x.percentile for x in fit.percentiles]
            assert values == sorted(values) and all(b - a >= 5e-5 for a, b in zip(levels, levels[1:]))


def test_g3_keeps_the_library_cdf_at_the_bound():
    """42673: some declared point within the library's window, so F(upper) is the library's own value."""
    shape = next(s for s in SHAPES if s["question_id"] == 42673)
    q = question_from(shape)
    for draw in shape["draws"]:
        p = percentiles(draw)
        fit = ng.fit_to_bounds(p, q)
        assert ng.cdf_at_bound(fit.percentiles, q, "upper") == pytest.approx(ng.cdf_at_bound(p, q, "upper"), abs=1e-6)


def test_g3_uses_the_minimum_when_nothing_is_near_the_range():
    """27552: every point is years past the open upper bound; the in-range mass is the library's minimum
    (about 1%), not a line from the closed lower bound (about 6%)."""
    shape = next(s for s in SHAPES if s["question_id"] == 27552)
    q = question_from(shape)
    for draw in shape["draws"]:
        p = percentiles(draw)
        assert ng.cdf_at_bound(p, q, "upper") > 0.05
        mass = in_range_mass(NumericDistribution.from_question(ng.fit_to_bounds(p, q).percentiles, q))
        assert 0.009 < mass < 0.013


def test_g3_changes_nothing_the_old_rule_accepts_on_the_dry_run():
    """Replays every numeric and date draw of the dry run: only the two lost questions change, so no
    pooled forecast on the other 38 questions moves."""
    changed, accepted = set(), 0
    for shape in SHAPES:
        q = question_from(shape)
        for draw in shape["draws"]:
            p = percentiles(draw)
            fit = ng.fit_to_bounds(p, q)
            if old_rule_rejects(p, q):
                changed.add(shape["question_id"])
                continue
            NumericDistribution.from_question(p, q)  # the library accepts it too
            accepted += 1
            assert not fit.fitted and fit.note is None and fit.percentiles == p
    assert changed == {27552, 42673}
    assert accepted == 72


# ---- G3 edge cases ---------------------------------------------------------------------


def test_g3_open_upper_numeric_preserves_cdf_and_tail():
    q = numeric_q(upper_bound=100, lower_bound=0, open_upper_bound=True)
    p = pct([40, 60, 80, 95, 150, 450])  # p90 at 3.5x the range past the bound
    fit = ng.fit_to_bounds(p, q)
    assert fit.fitted
    assert ng.cdf_at_bound(fit.percentiles, q, "upper") == pytest.approx(ng.cdf_at_bound(p, q, "upper"), abs=1e-9)
    loose_old, loose_new = ng._loose(p, q), ng._loose(fit.percentiles, q)
    for loc in [i / 50 for i in range(51)]:  # the CDF inside the range is unchanged
        assert loose_new._get_cdf_at(loc) == pytest.approx(loose_old._get_cdf_at(loc), abs=1e-9)


def test_g3_refuses_a_numeric_slip():
    q = numeric_q(upper_bound=100, lower_bound=0)
    fit = ng.fit_to_bounds(pct([40, 60, 80, 95, 150, 1500]), q)  # 14x the range past: a units slip?
    assert not fit.fitted and fit.note.startswith("refused")


def test_g3_does_not_refuse_far_dates():
    q = date_q()
    days = ["2027-02-01", "2027-06-01", "2028-01-01", "2030-01-01", "2040-01-01", "2060-01-01"]
    p = [Percentile(percentile=x.percentile, value=x.value.timestamp()) for x in date_pcts(days)]
    assert ng.fit_to_bounds(p, q).fitted


def test_g3_closed_bound_clips_like_the_library():
    """A closed upper bound: the fitted CDF equals the library's for the same values clipped to the bound
    (which the library accepts and handles that way)."""
    q = numeric_q(upper_bound=100, lower_bound=0, open_upper_bound=False)
    p = pct([40, 60, 80, 95, 150, 450])
    fit = ng.fit_to_bounds(p, q)
    assert fit.fitted
    clipped = pct([40, 60, 80, 95, 100, 100])
    assert NumericDistribution.from_question(fit.percentiles, q).get_cdf() == \
        NumericDistribution.from_question(clipped, q).get_cdf()


def test_g3_open_lower_bound_mirror():
    q = numeric_q(upper_bound=100, lower_bound=0, open_lower_bound=True, open_upper_bound=True)
    p = pct([-450, -50, 10, 30, 50, 70])
    fit = ng.fit_to_bounds(p, q)
    assert fit.fitted
    assert ng.cdf_at_bound(fit.percentiles, q, "lower") == pytest.approx(ng.cdf_at_bound(p, q, "lower"), abs=1e-9)
    NumericDistribution.from_question(fit.percentiles, q).get_cdf()


def test_g3_spacing_when_the_last_point_sits_at_the_bound():
    """A declared value exactly at the bound carries F(bound): the fit must keep percentiles 5e-5 apart."""
    q = numeric_q(upper_bound=100, lower_bound=0, open_upper_bound=True)
    p = pct([40, 60, 80, 100, 250, 450])
    fit = ng.fit_to_bounds(p, q)
    assert fit.fitted
    levels = [x.percentile for x in fit.percentiles]
    assert all(b - a >= 5e-5 for a, b in zip(levels, levels[1:]))
    assert ng.cdf_at_bound(fit.percentiles, q, "upper") == pytest.approx(0.6, abs=2e-4)


def test_g3_log_scaled_question():
    q = numeric_q(upper_bound=1000, lower_bound=1, zero_point=0, open_upper_bound=True, open_lower_bound=True)
    p = pct([5, 20, 100, 400, 900, 5000])  # p90 at 4x the range past the bound
    fit = ng.fit_to_bounds(p, q)
    assert fit.fitted
    assert ng.cdf_at_bound(fit.percentiles, q, "upper") == pytest.approx(ng.cdf_at_bound(p, q, "upper"), abs=1e-6)
    NumericDistribution.from_question(fit.percentiles, q).get_cdf()


def test_g3_discrete_question():
    q = discrete_q()  # closed bounds, 0.095 to 0.805
    p = pct([0.2, 0.3, 0.5, 0.7, 2.5, 4.0])
    fit = ng.fit_to_bounds(p, q)
    assert fit.fitted
    assert len(NumericDistribution.from_question(fit.percentiles, q).get_cdf()) == 72


def test_parsed_matches_written():
    q = numeric_q(upper_bound=100, lower_bound=0)
    values = [40, 60, 80, 95, 150, 450]
    assert ng.parsed_matches_written(pct(values), percentile_text(values), q)
    assert not ng.parsed_matches_written(pct([40, 60, 80, 95, 150, 4500]), percentile_text(values), q)
    assert not ng.parsed_matches_written(pct(values), "no lines here", q)
    dq = date_q()
    days = ["2027-02-01", "2027-06-01", "2028-01-01", "2030-01-01", "2040-01-01", "2060-01-01"]
    p = [Percentile(percentile=x.percentile, value=x.value.timestamp()) for x in date_pcts(days)]
    assert ng.parsed_matches_written(p, date_text(days), dq)
    assert not ng.parsed_matches_written(p, date_text(days[:5] + ["2061-01-01"]), dq)


# ---- G3 and G4 in the bot ----------------------------------------------------------------


def test_bot_numeric_fits_when_parsed_matches_written(monkeypatch):
    bot, q = make_bot(), numeric_q(upper_bound=100, lower_bound=0)
    values = [40, 60, 80, 95, 150, 450]
    fake_reasoning(monkeypatch, percentile_text(values))
    monkeypatch.setattr(main, "structure_output", Capture([pct(values)]))
    result = asyncio.run(bot._numeric_prompt_to_forecast(q, "PROMPT"))
    assert len(result.prediction_value.get_cdf()) == 201


def test_bot_numeric_not_fitted_when_parse_differs(monkeypatch):
    bot, q = make_bot(), numeric_q(upper_bound=100, lower_bound=0)
    values = [40, 60, 80, 95, 150, 450]
    fake_reasoning(monkeypatch, percentile_text([40, 60, 80, 95, 150, 300]))
    monkeypatch.setattr(main, "structure_output", Capture([pct(values)]))
    with pytest.raises(ValueError, match="don't match the forecaster's written"):
        asyncio.run(bot._numeric_prompt_to_forecast(q, "PROMPT"))


def test_the_library_no_longer_stops_a_slip_past_an_open_bound():
    """Why G3 carries the rule itself. If this fails, the library has changed again: re-read G3."""
    q = numeric_q(upper_bound=100, lower_bound=0, open_upper_bound=True)
    NumericDistribution.from_question(pct([4e4, 6e4, 8e4, 9.5e4, 1.1e5, 1.5e5]), q)  # accepted, all past the bound
    closed = numeric_q(upper_bound=100, lower_bound=0, open_upper_bound=False)
    with pytest.raises(ValueError):
        NumericDistribution.from_question(pct([4e4, 6e4, 8e4, 9.5e4, 1.1e5, 1.5e5]), closed)


@pytest.mark.parametrize("open_upper", [True, False])
def test_bot_drops_a_unit_slip_past_the_range(monkeypatch, open_upper):
    """The forecaster wrote and the parser read the same 1000x values, so G2 has nothing to compare."""
    bot, q = make_bot(), numeric_q(upper_bound=100, lower_bound=0, open_upper_bound=open_upper, unit_of_measure="")
    values = [40000, 60000, 80000, 95000, 110000, 150000]
    fake_reasoning(monkeypatch, percentile_text(values))
    monkeypatch.setattr(main, "structure_output", Capture([pct(values), pct(values)]))
    with pytest.raises(ValueError, match="Guard G3: refused"):
        asyncio.run(bot._numeric_prompt_to_forecast(q, "PROMPT"))


OPEN = dict(open_lower_bound=True, open_upper_bound=True, unit_of_measure="")


@pytest.mark.parametrize(("values", "kw", "below"), [
    ([0, 0, 5, 10, 20, 30], dict(lower_bound=0, upper_bound=100), 0.1),  # at the bound: an outcome of 0 is in range
    ([-3, -3, 5, 10, 20, 30], dict(lower_bound=0, upper_bound=100), 0.275),
    ([0, 0, 0, 7, 10, 12], dict(lower_bound=1, upper_bound=20), 0.43),
    ([1, 1, 5, 40, 200, 700], dict(lower_bound=1, upper_bound=1000, zero_point=0), 0.1),
    ([0, 0, 2, 5, 20, 100], dict(lower_bound=1, upper_bound=1000, zero_point=0), 0.2),  # at the zero point
    ([0, 0, 5, 5, 50, 1000], dict(lower_bound=10, upper_bound=100_000, zero_point=0), 0.65),  # and repeats above it
    ([0, 0, 5, 5, 5, 1000], dict(lower_bound=10, upper_bound=100_000, zero_point=0), 0.8),
])
def test_low_repeats_no_longer_lose_the_question(monkeypatch, values, kw, below):
    """These passed from_question and raised in get_cdf() at pooling, which lost the question."""
    bot, q = make_bot(), numeric_q(**OPEN, **kw)
    alone = NumericDistribution.from_question(pct(values), q)
    with pytest.raises(ValueError):
        alone.get_cdf()  # if this stops raising, the library is fixed and the spread can go
    fake_reasoning(monkeypatch, percentile_text(values))
    monkeypatch.setattr(main, "structure_output", Capture([pct(values)]))
    cdf = asyncio.run(bot._numeric_prompt_to_forecast(q, "PROMPT")).prediction_value.get_cdf()
    assert cdf[0].percentile == pytest.approx(below, abs=0.02)


@pytest.mark.parametrize(("values", "kw"), [
    ([-3, 0, 0, 5, 10, 20], dict(lower_bound=0, upper_bound=100)),
    ([98, 99, 99, 2000, 30000, 90000], dict(lower_bound=100, upper_bound=1_000_100)),
    ([0, 1, 5, 5, 5, 30], dict(lower_bound=0, upper_bound=100)),
    ([2, 3, 5, 100, 100, 100], dict(lower_bound=0, upper_bound=100)),
])
def test_a_draw_the_library_can_use_is_untouched(values, kw):
    q = numeric_q(**OPEN, **kw)
    assert ng.build_distribution(pct(values), q) == NumericDistribution.from_question(pct(values), q)


def test_separate_low_repeats_never_reaches_a_neighbour():
    q = numeric_q(lower_bound=100, upper_bound=1_000_100, **OPEN)
    for values in ([98, 99, 99, 99, 2000, 30000], [100, 100, 100, 100.5, 2000, 30000]):
        out = [p.value for p in ng.separate_low_repeats(pct(values), q)]
        assert out == sorted(set(out)) and len(out) == 6
        assert max(abs(a - b) for a, b in zip(out, values)) < 1
    closed = numeric_q(lower_bound=0, upper_bound=100, open_lower_bound=False)
    assert ng.separate_low_repeats(pct([0, 0, 5, 10, 20, 30]), closed) == pct([0, 0, 5, 10, 20, 30])


def test_repeated_dates_at_an_open_lower_bound_give_a_usable_cdf(monkeypatch):
    """Dates are large timestamps, so the library divides by zero here instead of raising ValueError."""
    freeze_today(monkeypatch, datetime(2026, 12, 14, tzinfo=timezone.utc))
    bot, q = make_bot(), date_q(lower=datetime(2027, 1, 1), upper=datetime(2027, 12, 31), open_lower=True)
    days = ["2027-01-01", "2027-01-01", "2027-03-01", "2027-05-01", "2027-07-01", "2027-10-01"]
    fake_reasoning(monkeypatch, date_text(days))
    monkeypatch.setattr(main, "structure_output", Capture([date_pcts(days)]))
    cdf = asyncio.run(bot._date_prompt_to_forecast(q, "PROMPT")).prediction_value.get_cdf()
    assert len(cdf) == 201 and cdf[0].percentile == pytest.approx(0.1, abs=0.02)


@pytest.mark.parametrize("kind", ["numeric", "repeats", "date"])
def test_an_unusable_cdf_drops_only_its_draw(monkeypatch, kind):
    freeze_today(monkeypatch, datetime(2026, 12, 14, tzinfo=timezone.utc))
    bot = make_bot()
    if kind != "date":  # repeats: still unusable after they are spread
        q = numeric_q(upper_bound=100, lower_bound=0, open_lower_bound=True)
        values = [0, 0, 30, 40, 50, 60] if kind == "repeats" else [10, 20, 30, 40, 50, 60]
        text, parsed, forecast = percentile_text(values), pct(values), bot._numeric_prompt_to_forecast
    else:
        q = date_q(lower=datetime(2027, 1, 1), upper=datetime(2027, 12, 31))
        days = ["2027-02-01", "2027-03-01", "2027-04-01", "2027-05-01", "2027-07-01", "2027-10-01"]
        text, parsed, forecast = date_text(days), date_pcts(days), bot._date_prompt_to_forecast
    fake_reasoning(monkeypatch, text)
    monkeypatch.setattr(main, "structure_output", Capture([parsed]))
    monkeypatch.setattr(NumericDistribution, "get_cdf", lambda self: (_ for _ in ()).throw(ValueError("bad cdf")))
    with pytest.raises(ValueError, match="bad cdf"):  # inside the draw, where the library drops it alone
        asyncio.run(forecast(q, "PROMPT"))


def test_outside_window_edges():
    assert not ng.outside_window([0, 300], 0, 100)  # exactly 2x the range past
    assert ng.outside_window([0, 300.1], 0, 100) and ng.outside_window([50, -200.1], 0, 100)
    assert not ng.outside_window([125], 0, 100) and ng.outside_window([125.1], 0, 100)


def freeze_today(monkeypatch, day: datetime):
    real = main.datetime

    class Frozen(real):  # type: ignore[misc, valid-type]
        @classmethod
        def now(cls, tz=None):
            return day.astimezone(tz) if tz else day.replace(tzinfo=None)

    monkeypatch.setattr(main, "datetime", Frozen)


def test_pin_date_matches_template(monkeypatch):
    """On a forecast inside the range and after today, the override matches main.py's date method:
    the forecaster call, the parser text and keyword arguments, and the CDF."""
    freeze_today(monkeypatch, datetime(2026, 3, 1, tzinfo=timezone.utc))
    bot, q = make_bot(), date_q()
    days = ["2026-04-01", "2026-05-01", "2026-06-15", "2026-08-01", "2026-10-01", "2026-11-15"]
    template_seen, ours_seen = [], []
    template, ours = Capture([date_pcts(days)]), Capture([date_pcts(days)])
    fake_reasoning(monkeypatch, date_text(days), template_seen)
    monkeypatch.setattr(main, "structure_output", template)
    a = asyncio.run(main.SpringTemplateBot2027._date_prompt_to_forecast(bot, q, "PROMPT"))
    fake_reasoning(monkeypatch, date_text(days), ours_seen)
    monkeypatch.setattr(main, "structure_output", ours)
    b = asyncio.run(bot._date_prompt_to_forecast(q, "PROMPT"))
    assert template_seen == ours_seen
    assert len(template.calls) == len(ours.calls) == 1
    for key in ("text", "output_type", "kwargs"):
        assert template.calls[0][key] == ours.calls[0][key], key
    assert a.reasoning == b.reasoning
    assert a.prediction_value.get_cdf() == b.prediction_value.get_cdf()


def test_bot_date_fits_42673_shape(monkeypatch):
    freeze_today(monkeypatch, datetime(2026, 12, 14, tzinfo=timezone.utc))
    bot, q = make_bot(), date_q(lower=datetime(2026, 3, 22), upper=datetime(2026, 12, 31))
    days = ["2027-02-20", "2027-04-20", "2027-07-20", "2027-10-20", "2028-03-15", "2028-10-01"]
    fake_reasoning(monkeypatch, date_text(days))
    monkeypatch.setattr(main, "structure_output", Capture([date_pcts(days)]))
    result = asyncio.run(bot._date_prompt_to_forecast(q, "PROMPT"))
    assert len(result.prediction_value.get_cdf()) == 201
    # The fitted values, not the declared ones: 0.3.8 accepts these dates unfitted, so a valid CDF proves nothing.
    span = q.upper_bound - q.lower_bound
    assert max(p.value for p in result.prediction_value.declared_percentiles) == pytest.approx(
        (q.upper_bound + span).timestamp())


def test_bot_drops_a_far_date_draw_the_parser_misread(monkeypatch):
    freeze_today(monkeypatch, datetime(2026, 12, 14, tzinfo=timezone.utc))
    bot, q = make_bot(), date_q(lower=datetime(2026, 3, 22), upper=datetime(2026, 12, 31))
    days = ["2027-02-20", "2027-04-20", "2027-07-20", "2027-10-20", "2028-03-15", "2028-10-01"]
    fake_reasoning(monkeypatch, date_text(days[:5] + ["2031-10-01"]))
    monkeypatch.setattr(main, "structure_output", Capture([date_pcts(days)]))
    with pytest.raises(ValueError, match="don't match the forecaster's written"):
        asyncio.run(bot._date_prompt_to_forecast(q, "PROMPT"))


def test_g4_reasks_once_then_uses_the_new_dates(monkeypatch):
    freeze_today(monkeypatch, datetime(2026, 12, 14, tzinfo=timezone.utc))
    bot, q = make_bot(), date_q(lower=datetime(2026, 3, 22), upper=datetime(2027, 12, 31))
    early = ["2026-07-15", "2027-02-20", "2027-06-15", "2027-10-15", "2027-11-01", "2027-12-01"]
    later = ["2027-01-15", "2027-02-20", "2027-06-15", "2027-10-15", "2027-11-01", "2027-12-01"]
    seen = []
    fake_reasoning(monkeypatch, date_text(early), seen)
    capture = Capture([date_pcts(early), date_pcts(later)])
    monkeypatch.setattr(main, "structure_output", capture)
    result = asyncio.run(bot._date_prompt_to_forecast(q, "PROMPT"))
    assert len(seen) == 2 and "today is 2026-12-14" in seen[1][1] and seen[1][1].startswith("PROMPT")
    assert "has not happened yet" in seen[1][1] and "keep those dates" in seen[1][1]
    assert min(p.value for p in result.prediction_value.declared_percentiles) == \
        datetime(2027, 1, 15, tzinfo=timezone.utc).timestamp()


def test_g4_keeps_the_second_answer(monkeypatch):
    """Some questions can resolve to a past date: a forecaster who keeps early dates after the re-ask is
    used as is (what happens today), not dropped."""
    freeze_today(monkeypatch, datetime(2026, 12, 14, tzinfo=timezone.utc))
    bot, q = make_bot(), date_q(lower=datetime(2026, 3, 22), upper=datetime(2027, 12, 31))
    early = ["2026-07-15", "2027-02-20", "2027-06-15", "2027-10-15", "2027-11-01", "2027-12-01"]
    seen = []
    fake_reasoning(monkeypatch, date_text(early), seen)
    monkeypatch.setattr(main, "structure_output", Capture([date_pcts(early)]))
    result = asyncio.run(bot._date_prompt_to_forecast(q, "PROMPT"))
    assert len(seen) == 2
    assert min(p.value for p in result.prediction_value.declared_percentiles) == \
        datetime(2026, 7, 15, tzinfo=timezone.utc).timestamp()


def test_g4_allows_today_and_yesterday():
    today = date(2026, 12, 14)
    p = [Percentile(percentile=0.1, value=datetime(2026, 12, 13, tzinfo=timezone.utc).timestamp()),
         Percentile(percentile=0.9, value=datetime(2027, 1, 1, tzinfo=timezone.utc).timestamp())]
    assert ng.dates_before_today(p, today) is None
    p[0] = Percentile(percentile=0.1, value=(datetime(2026, 12, 14, tzinfo=timezone.utc) - timedelta(days=3)).timestamp())
    assert ng.dates_before_today(p, today)


# ---- Wikipedia currency and number templates ----------------------------------------------


@pytest.mark.parametrize(("wikitext", "expected"), [
    # the dry run's blank infobox lines (NVIDIA, S&P 500), with the arrow icons Wikipedia puts before them
    ("{{Infobox company\n| revenue = {{increase}} {{US$|215.9}} billion (FY26)\n}}", "revenue: US$215.9 billion (FY26)"),
    ("{{Infobox stock market index\n| mcap = {{US$|67.9 trillion}} (as of Oct 30, 2026)\n}}",
     "mcap: US$67.9 trillion (as of Oct 30, 2026)"),
    ("{{USD|5}} {{US dollar|6}} {{€|7}} {{EUR|8}} {{£|9}} {{GBP|10}} {{¥|11}} {{JPY|12}} {{INR}}13",
     "US$5 US$6 €7 €8 £9 £10 ¥11 ¥12 ₹13"),
    ("{{val|1.23|e=9|u=m}}", "1.23×10^9 m"),
    ("{{nts|42}}", "42"),
    ("{{formatnum:1234567}}", "1,234,567"),
])
def test_wiki_renders_currency_and_numbers(wikitext, expected):
    assert wiki_research.to_text(wikitext) == expected


def test_wiki_never_renders_an_inflation_year():
    """{{US$|800|1976}} would be inflated to today's dollars by Wikipedia's server: a leak in backtests."""
    text = wiki_research.to_text("Price {{US$|800|1976}} then {{Inflation|US|800|1976}} {{ntsh|5}}.")
    assert "1976" not in text and "US$800" in text and "5" not in text.replace("US$800", "")


# ---- Draws keyed by question --------------------------------------------------------------


def test_group_subquestions_keep_separate_draws():
    bot = make_bot()
    a = numeric_q(page_url="https://example.test/group", id_of_question=1)
    b = numeric_q(page_url="https://example.test/group", id_of_question=2)

    class Pred:
        def __init__(self, v):
            self.prediction_value = v

    bot._record_draw(a, "m", Pred(0.1))
    bot._record_draw(b, "m", Pred(0.2))
    bot._record_draw(a, "m", Pred(0.3))
    assert bot.draws[ckai_bot.draw_key(a)] == [("m", 0.1), ("m", 0.3)]
    assert bot.draws[ckai_bot.draw_key(b)] == [("m", 0.2)]


# ---- Review findings (Dec 14) --------------------------------------------------------------


def test_g3_straddle_keeps_the_library_cdf_at_both_bounds():
    """Points far past both open bounds, none within +/-25%: the library's own CDF at each bound is kept
    (the first version moved 74% of the mass below the range)."""
    q = numeric_q(upper_bound=10, lower_bound=0, open_lower_bound=True, open_upper_bound=True)
    p = [Percentile(percentile=a, value=b) for a, b in [(0.05, -30), (0.25, -3), (0.75, 13), (0.95, 40)]]
    fit = ng.fit_to_bounds(p, q)
    assert fit.fitted
    for side in ("lower", "upper"):
        assert ng.cdf_at_bound(fit.percentiles, q, side) == pytest.approx(ng.cdf_at_bound(p, q, side), abs=1e-3)


@pytest.mark.parametrize("open_lower", [True, False])
def test_g3_minimum_keeps_the_mass_past_the_other_bound(open_lower):
    q = numeric_q(upper_bound=10, lower_bound=0, open_lower_bound=open_lower, open_upper_bound=True)
    p = pct([20, 25, 30, 40, 60, 80])
    fit = ng.fit_to_bounds(p, q)
    assert fit.fitted
    f_lo = ng.cdf_at_bound(p, q, "lower") if open_lower else 0.0
    assert ng.cdf_at_bound(fit.percentiles, q, "lower") == pytest.approx(f_lo, abs=1e-3)
    assert ng.cdf_at_bound(fit.percentiles, q, "upper") == pytest.approx(f_lo + 1e-3, abs=1e-3)


def test_g3_minimum_mirror_keeps_the_mass_above():
    q = numeric_q(upper_bound=10, lower_bound=0, open_lower_bound=True, open_upper_bound=True)
    p = pct([-80, -60, -40, -30, -25, -20])
    fit = ng.fit_to_bounds(p, q)
    assert fit.fitted
    f_hi = ng.cdf_at_bound(p, q, "upper")
    assert f_hi < 0.96  # the library leaves about 5% above the range
    assert ng.cdf_at_bound(fit.percentiles, q, "upper") == pytest.approx(f_hi, abs=1e-3)


def test_parse_that_dropped_levels_does_not_match():
    q = numeric_q(upper_bound=10, lower_bound=0)
    written = [5, 8, 30, 40, 50, 60]
    parsed = [Percentile(percentile=a, value=b) for a, b in zip(LEVELS[2:], written[2:])]
    assert not ng.parsed_matches_written(parsed, percentile_text(written), q)


def test_g3_far_refusal_on_log_questions_is_a_factor():
    q = numeric_q(upper_bound=100, lower_bound=10, zero_point=0, open_upper_bound=True, open_lower_bound=True)
    assert ng.fit_to_bounds(pct([20, 40, 60, 90, 300, 5000]), q).fitted  # 54 ranges linear, 50x the bound
    for slip in (1e3, 1e6):  # a forecaster who wrote the wrong unit
        fit = ng.fit_to_bounds(pct([v * slip for v in (20, 30, 40, 60, 80, 90)]), q)
        assert not fit.fitted and fit.note.startswith("refused")


@pytest.mark.parametrize(("open_lower", "open_upper", "values"), [
    (True, False, [20, 30, 40, 60, 70, 80]),  # every point past the closed upper bound
    (False, True, [-80, -70, -60, -40, -30, -20]),  # every point past the closed lower bound
])
def test_g3_all_past_a_closed_bound_clips_like_the_library(open_lower, open_upper, values):
    q = numeric_q(upper_bound=10, lower_bound=0, open_lower_bound=open_lower, open_upper_bound=open_upper)
    fit = ng.fit_to_bounds(pct(values), q)
    assert fit.fitted, fit.note
    clipped = pct([min(max(v, 0), 10) for v in values])
    assert NumericDistribution.from_question(fit.percentiles, q).get_cdf() == \
        NumericDistribution.from_question(clipped, q).get_cdf()
