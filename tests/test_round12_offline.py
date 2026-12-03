"""Offline tests for round 12 (benchmarks/PLAN-round12-similar-questions.md v2): known dates, eligibility,
retrieval tokens, the block, the regression. No network, no model calls."""

from __future__ import annotations

import math
import random
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtest import round12 as R  # noqa: E402


def test_text_deadline_reads_the_leak_examples():
    assert R.text_deadline("Will Albania's PM resign before September 1, 2026?", 2026) == date(2026, 9, 1)
    assert R.text_deadline("Will Elon Musk be a trillionaire on August 31, 2026?", 2026) == date(2026, 8, 31)
    assert R.text_deadline("Hormuz traffic returns to normal by end of September?", 2026) == date(2026, 9, 30)
    assert R.text_deadline("Will X happen in 2027?", 2026) == date(2027, 12, 31)
    assert R.text_deadline("Will it rain?", 2026) is None


def _item(**kw):
    base = {"source": "polymarket", "id": "p1", "question": "Will A happen by July 1?", "group": "g1",
            "close": "2026-07-01", "known_date": "2026-07-01", "outcome": 0}
    return {**base, **kw}


def test_eligibility_gap_close_group_and_copies():
    test = {"source": "metaculus", "id": "t1", "question": "Will A happen by September 1?", "group": "gt"}
    t = date(2026, 8, 6)
    assert R.eligible(_item(), test, t)
    assert not R.eligible(_item(known_date="2026-07-31"), test, t)  # within 7 days
    assert not R.eligible(_item(source="metaculus", known_date="2026-07-25"), test, t)  # within 14 days
    assert not R.eligible(_item(close="2026-12-31"), test, t)  # later deadline: left out even if resolved early
    assert not R.eligible(_item(group="gt"), test, t)
    assert not R.eligible(_item(question="Will A happen by September 1? [Polymarket]"), test, t)


def test_tokens_mask_numbers_and_dates():
    a, b = R.tokens("Will WTI hit $90 in August?"), R.tokens("Will WTI hit $120 in May?")
    assert a == b


def test_block_has_no_prices():
    text = R.block([{"question": "Will A?", "known_date": "2026-07-01", "outcome": 1}])
    assert "resolved Yes" in text and "%" not in text


def test_fit_recovers_parameters():
    rng = random.Random(0)
    xs, ys = [], []
    for _ in range(3000):
        x = rng.gauss(0, 1)
        ys.append(int(rng.random() < 1 / (1 + math.exp(-(0.5 + 1.5 * x)))))
        xs.append([x])
    w = R._fit(xs, ys, ridge=0.0)
    assert abs(w[0] - 0.5) < 0.15 and abs(w[1] - 1.5) < 0.2
