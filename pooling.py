"""
Pooling of one question's binary forecasts (BINARY_POOL), shared by the bot and the
backtest (backtest/explore_pooling.py), so what is scored offline is what would run.

- median (default): the library's own pooling (BinaryReport.aggregate_predictions),
  unchanged.
- logodds: the mean of the forecasts' log-odds, turned back into a probability (the
  geometric mean of odds). Each forecast is first clipped to main.py's 1-99% range,
  so one extreme draw can't dominate; the result stays in that range.

Why logodds is a candidate: the backtests so far compared the median with the mean,
a trimmed mean and extremizing (backtest/score.py), and median with mean for numeric
and multiple-choice questions (backtest/round9.py --pool), but never the geometric
mean of odds for binary questions. It sits between the median and an extremized
mean: when the draws agree it moves little; when an ensemble's models disagree it
keeps more of a confident model's signal than the median does. Off until a backtest
supports it.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence

BINARY_POOLS = ("median", "logodds")
CLIP = (0.01, 0.99)  # main.py clamps each binary forecast to this range


def _clip(p: float) -> float:
    return min(max(float(p), CLIP[0]), CLIP[1])


def logit(p: float) -> float:
    p = _clip(p)
    return math.log(p / (1 - p))


def pool_binary(predictions: Sequence[float], method: str) -> float:
    """One probability from a question's binary forecasts."""
    if not predictions:
        raise ValueError("Cannot pool an empty list of predictions")
    for p in predictions:
        if not 0 <= p <= 1:
            raise ValueError(f"A binary prediction must be from 0 to 1, not {p}")
    if method == "median":
        return float(statistics.median(predictions))
    if method == "logodds":
        mean = statistics.fmean(logit(p) for p in predictions)
        return _clip(1 / (1 + math.exp(-mean)))
    raise ValueError(f"Unknown binary pool {method!r}; one of {', '.join(BINARY_POOLS)}")
