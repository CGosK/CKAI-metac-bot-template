"""
Tail floor for numeric forecasts (round 9b; benchmarks/PLAN-round9-confirm2.md, local).

After the bot pools its forecasts (forecasting_tools NumericReport.aggregate_predictions: pointwise median of
the CDFs, then NumericDistribution.from_question), at least `floor` of the probability is kept beyond each open
bound: the mass below the lower bound and above the upper bound is raised to `floor` where it is smaller, and the
in-range mass is scaled down to make room. The result goes through from_question again, the library's own
standardisation, which keeps about 0.988 x floor + 0.001 beyond each open bound.

Why: in round 9, asking for 11 percentiles (1 to 99) sharpened forecasts but left as little as 0.7% beyond the
bounds, and lost heavily when outcomes fell outside the range; the template's 6 percentiles always leave at least
5% there, so a floor of 0.05 or less never changes a template forecast.

Used by CkaiBot when NUMERIC_TAIL_FLOOR is set (continuous numeric questions only) and by backtest/round9.py's
scoring, so the backtest scores exactly what the bot would submit.
"""

from __future__ import annotations

from collections.abc import Sequence

MIN_INNER = 0.02  # the floor is skipped when it would leave less than this inside the range
MIN_STEP = 6e-5  # the library refuses CDF points closer than 5e-5; keep a margin


def floor_cdf(cdf: Sequence[float], floor: float, open_lower: bool, open_upper: bool) -> list[float]:
    """CDF heights with at least `floor` below the lower bound and above the upper bound (open bounds only).
    cdf[0] is P(outcome < lower bound) and 1 - cdf[-1] is P(outcome > upper bound), as in the library."""
    if not 0 <= floor < 0.5:
        raise ValueError(f"tail floor must be in [0, 0.5), not {floor}")
    pmf = [cdf[0], *(b - a for a, b in zip(cdf, cdf[1:])), 1 - cdf[-1]]
    below = max(pmf[0], floor) if open_lower else pmf[0]
    above = max(pmf[-1], floor) if open_upper else pmf[-1]
    if below == pmf[0] and above == pmf[-1]:
        return list(cdf)
    inner = pmf[1:-1]
    total = sum(inner)
    if total <= 0 or 1 - below - above < MIN_INNER:
        return list(cdf)  # nearly all the mass is beyond a bound: the floor can't be met sensibly
    scale = (1 - below - above) / total
    out, acc = [], below
    out.append(acc)
    for x in inner:
        acc += x * scale
        out.append(acc)
    for i in range(1, len(out)):  # keep the library's minimum spacing after the rescale
        if out[i] - out[i - 1] < MIN_STEP:
            out[i] = out[i - 1] + MIN_STEP
    return out


def apply_floor(distribution, question, floor: float):
    """The pooled NumericDistribution with the tail floor, standardised by the library; unchanged if the floor
    is 0 or already met."""
    from forecasting_tools.data_models.numeric_report import NumericDistribution, Percentile

    if floor <= 0:
        return distribution
    cdf = distribution.get_cdf()
    heights = [p.percentile for p in cdf]
    new = floor_cdf(heights, floor, question.open_lower_bound, question.open_upper_bound)
    if new == heights or new[-1] >= 1:
        return distribution
    try:
        floored = NumericDistribution.from_question(
            [Percentile(value=p.value, percentile=h) for p, h in zip(cdf, new)], question
        )
        floored.get_cdf()  # publishing calls this: a floored CDF can pass the line above and still fail here
        return floored
    except (ValueError, ArithmeticError):  # the library refuses the floored CDF: submit the pooled forecast unchanged
        return distribution


def floor_prediction(prediction, question, floor: float):
    """apply_floor on a continuous numeric question, and on each continuous numeric branch of a conditional
    question's prediction (the library pools those branches inside ConditionalReport). Anything else unchanged."""
    from forecasting_tools import ConditionalQuestion, DiscreteQuestion, NumericQuestion
    from forecasting_tools.data_models.numeric_report import NumericDistribution

    def continuous(q) -> bool:
        return isinstance(q, NumericQuestion) and not isinstance(q, DiscreteQuestion)

    if floor <= 0:
        return prediction
    if continuous(question):
        return apply_floor(prediction, question, floor)
    if isinstance(question, ConditionalQuestion):
        updates = {}
        for pred_name, q_name in (("prediction_yes", "question_yes"), ("prediction_no", "question_no"),
                                  ("child", "child")):
            sub_q, sub_p = getattr(question, q_name, None), getattr(prediction, pred_name, None)
            if continuous(sub_q) and isinstance(sub_p, NumericDistribution):
                updates[pred_name] = apply_floor(sub_p, sub_q, floor)
        if updates:
            return prediction.model_copy(update=updates)
    return prediction


def tail_mass(distribution) -> tuple[float, float]:
    """(P(below the lower bound), P(above the upper bound)) of a distribution."""
    cdf = distribution.get_cdf()
    return cdf[0].percentile, 1 - cdf[-1].percentile
