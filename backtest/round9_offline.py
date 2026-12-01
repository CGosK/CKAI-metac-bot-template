"""
Round 9's pre-registered offline analyses that hadn't run (benchmarks/PLAN-technique-screen.md, sections N and M
"Offline, no calls"; FACTCHECK-round9.md #85), run under benchmarks/PLAN-round10.md v2 section 1. No model calls.

    uv run python -m backtest.round9_offline widening    # numeric widening factor: fit on screen, check on confirm
    uv run python -m backtest.round9_offline tails       # round 8's O1 in-range tail shape, confirmation draws
    uv run python -m backtest.round9_offline mcfloor     # multiple-choice option floor: fit on screen, check on confirm

Every forecast goes through the live path round 9b scores (round9b.live_cdf: each draw's library CDF, pooled by
pointwise median, NumericDistribution.from_question, then the tail floor where the arm has one). Gains are paired
per item, cluster t over T dates (round9.paired). Confirmation rule (as round 9's): mean gain above 0 with a 95%
interval above 0.

- widening: each draw's declared percentiles scaled about its median by w (scoring_numeric.widen), grid 1.0 to
  3.0 by 0.1 limited to w the live parser accepts for every screen item; w chosen by the screen weeks' mean of
  T-date cluster means (single draws); checked on the confirmation weeks' 3 pooled draws, widened vs not. The
  template (r9-n0 -> r9-nc0) decides; num11 with the 3% floor (r9-n1 -> r9-nc1) is reported.
- tails (round 8 O1, PLAN-refine-round8-numeric.md): T0 the library CDF; T1 replaces it between p90 and an open
  upper bound (p10 and an open lower bound) with a density that starts at the p80-to-p90 (p20-to-p10) density
  and changes exponentially, its rate set so the in-range tail holds the mass T0 puts there; mass beyond the bound
  stays T0's. Forecasts with p10 or p90 at or beyond a bound keep T0. Template confirmation draws (r9-nc0).
  Rule: T1 over T0 if the gain's 95% lower bound is above 0 and the median gain over items whose outcome lies
  outside the declared [p10, p90] (median over draws) is not negative.
- mcfloor: after mean pooling (the live MC aggregation), every option below f is raised to f and the mass taken
  proportionally from the others; f in {0, 0.001, 0.005, 0.01, 0.02} chosen on the screen weeks (r9-m0, single
  draws), checked on the confirmation weeks (r9-mc0, 3 draws pooled by mean) against f = 0. The arms (m1/m2,
  mc1/mc2) are reported.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from bisect import bisect_left

from backtest import round5, round9, round9b
from backtest import scoring_numeric as sn

OUT = round5.OUT
W_GRID = [round(1.0 + 0.1 * i, 1) for i in range(21)]
F_GRID = [0.0, 0.001, 0.005, 0.01, 0.02]


def items(kind: str, split: str) -> dict[str, dict]:
    meta = json.loads(round9.OUTCOMES.read_text())
    return {q["id"]: q for q in meta["questions"] if q["question_type"] == kind and q["role"] == "primary"
            and q["split"] == split and q["outcome"] is not None}


def pct(row: dict) -> list[list[float]]:
    p = row["percentiles"]
    return json.loads(p) if isinstance(p, str) else p


def draw_cdf(q: dict, percentiles: list[list[float]]) -> list[float]:
    return sn.library_cdf(percentiles, q["lower_bound"], q["upper_bound"])


def score_cdfs(q: dict, cdfs: list[list[float]], floor: float) -> float:
    """Pooled and submitted as live, then scored."""
    final = round9b.live_cdf(q, [{"cdf": c} for c in cdfs], floor)
    return sn.numeric_baseline(final, q["outcome"], q["lower_bound"], q["upper_bound"])


def check_reconstruction(qs: dict, rows: dict, n: int = 20) -> float:
    """Largest gap between a saved draw's library CDF and the one rebuilt from its declared percentiles."""
    gap = 0.0
    for qid in list(qs)[:n]:
        for r in rows.get(qid, []):
            saved = json.loads(r["cdf"]) if isinstance(r["cdf"], str) else r["cdf"]
            gap = max(gap, max(abs(a - b) for a, b in zip(saved, draw_cdf(qs[qid], pct(r)))))
    return gap


# ---------------------------------------------------------------- widening


def widening_arm(screen_batch: str, confirm_batch: str, floor: float) -> dict:
    screen, confirm = items("numeric", "screen"), items("numeric", "confirm")
    s_rows, c_rows = round9.batch_rows(screen_batch), round9.batch_rows(confirm_batch)
    s_ids = [i for i in screen if s_rows.get(i)]
    allowed = [w for w in W_GRID if all(sn.strict_ok(sn.widen(pct(s_rows[i][0]), w), screen[i]["lower_bound"],
                                                     screen[i]["upper_bound"]) for i in s_ids)]
    groups = {i: screen[i]["cluster"] for i in s_ids}
    fit = {}
    for w in allowed:
        vals = {i: score_cdfs(screen[i], [draw_cdf(screen[i], sn.widen(pct(s_rows[i][0]), w))], floor) for i in s_ids}
        fit[w] = round9.cluster_means(vals, groups)
    w_best = max(allowed, key=lambda w: fit[w])
    c_ids = [i for i in confirm if len(c_rows.get(i, [])) >= 2]
    diffs = {}
    for i in c_ids:
        q, rs = confirm[i], c_rows[i][:3]
        base = score_cdfs(q, [draw_cdf(q, pct(r)) for r in rs], floor)
        wide = score_cdfs(q, [draw_cdf(q, sn.widen(pct(r), w_best)) for r in rs], floor)
        diffs[i] = wide - base
    test = round9.paired(diffs, {i: confirm[i]["cluster"] for i in c_ids})
    return {"screen": screen_batch, "confirm": confirm_batch, "floor": floor, "grid_allowed": [allowed[0], allowed[-1]],
            "screen_fit": fit, "w": w_best, "w_at_grid_top": w_best == allowed[-1], "screen_items": len(s_ids),
            "confirm_items": len(c_ids), "confirm_gain": test, "passes": w_best != 1.0 and test["ci95"][0] > 0,
            "reconstruction_gap": check_reconstruction(confirm, c_rows)}


def widening() -> dict:
    return {"template": widening_arm("r9-n0", "r9-nc0", 0.0),
            "num11_floor": widening_arm("r9-n1", "r9-nc1", round9b.FLOOR),
            "rule": "the template's confirm gain (widened minus not, 3 pooled draws) has a 95% interval above 0"}


# ---------------------------------------------------------------- tails (round 8 O1)


RAW_STEP = 1e-6  # at most 2e-4 of mass moved in all; see exp_tails


def _rate(mass: float, density: float, length: float) -> float:
    """lambda with mass * lambda / (1 - exp(-lambda * length)) = density (lambda 0: mass / length)."""
    def g(lam: float) -> float:
        if abs(lam * length) < 1e-9:
            return mass / length
        return mass * lam / -math.expm1(-lam * length)

    lo, hi = -60 / length, 60 / length
    for _ in range(200):
        mid = (lo + hi) / 2
        if g(mid) < density:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _tail_share(lam: float, dist: float, length: float) -> float:
    """Share of the tail mass within `dist` of where the tail starts."""
    if abs(lam * length) < 1e-9:
        return dist / length
    return math.expm1(-lam * dist) / math.expm1(-lam * length)


def raw_distribution(q: dict, percentiles: list[list[float]]):
    """The library's distribution for one draw with standardisation off: get_cdf gives the raw CDF, and the
    instance's _standardize_cdf turns a raw CDF into what get_cdf returns when standardisation is on."""
    from forecasting_tools.data_models.numeric_report import NumericDistribution, Percentile

    return NumericDistribution(
        declared_percentiles=[Percentile(percentile=p, value=v) for p, v in percentiles],
        open_upper_bound=True, open_lower_bound=True, upper_bound=q["upper_bound"], lower_bound=q["lower_bound"],
        zero_point=None, cdf_size=201, standardize_cdf=False)


def exp_tails(q: dict, percentiles: list[list[float]]) -> list[float] | None:
    """T1 for one draw (standardised as the library does), or None when it keeps T0 (p10 or p90 at or beyond a
    bound). The tails are replaced in the raw CDF, before standardisation, as round 8's O1 specifies."""
    lo, hi = q["lower_bound"], q["upper_bound"]
    v = {round(p, 2): x for p, x in percentiles}
    v10, v20, v80, v90 = v[0.1], v[0.2], v[0.8], v[0.9]
    if not (lo < v10 and v90 < hi and v20 > v10 and v90 > v80):
        return None
    dist = raw_distribution(q, percentiles)
    t0 = [p.percentile for p in dist.get_cdf()]
    xs = [lo + (hi - lo) * i / 200 for i in range(201)]

    def at(x: float) -> float:
        j = bisect_left(xs, x)
        if j <= 0:
            return t0[0]
        if j >= len(xs):
            return t0[-1]
        a = (x - xs[j - 1]) / (xs[j] - xs[j - 1])
        return t0[j - 1] + a * (t0[j] - t0[j - 1])

    out = list(t0)
    f90, m_up = at(v90), t0[-1] - at(v90)
    if m_up > 0:
        lam = _rate(m_up, 0.1 / (v90 - v80), hi - v90)
        for j, x in enumerate(xs):
            if x > v90:
                out[j] = f90 + m_up * _tail_share(lam, x - v90, hi - v90)
    f10, m_lo = at(v10), at(v10) - t0[0]
    if m_lo > 0:
        lam = _rate(m_lo, 0.1 / (v20 - v10), v10 - lo)
        for j, x in enumerate(xs):
            if x < v10:
                out[j] = f10 - m_lo * _tail_share(lam, v10 - x, v10 - lo)
    for j in range(1, len(out)):  # a fast-decaying tail is nearly flat; keep raw steps >= RAW_STEP so the
        out[j] = max(out[j], out[j - 1] + RAW_STEP)  # standardised CDF clears the library's 5e-5 minimum step
    return dist._standardize_cdf(out)


def standardise_check(qs: dict, rows: dict, n: int = 20) -> float:
    """Largest gap between the library CDF and the raw CDF standardised by hand (checks the T1 path)."""
    gap = 0.0
    for qid in list(qs)[:n]:
        for r in rows.get(qid, []):
            dist = raw_distribution(qs[qid], pct(r))
            raw = [p.percentile for p in dist.get_cdf()]
            gap = max(gap, max(abs(a - b) for a, b in zip(dist._standardize_cdf(raw), draw_cdf(qs[qid], pct(r)))))
    return gap


def tails(batch: str = "r9-nc0") -> dict:
    confirm = items("numeric", "confirm")
    rows = round9.batch_rows(batch)
    ids = [i for i in confirm if len(rows.get(i, [])) >= 2]
    path_gap = standardise_check(confirm, rows)
    diffs, outside, kept = {}, [], 0
    for i in ids:
        q, rs = confirm[i], rows[i][:3]
        t0 = [draw_cdf(q, pct(r)) for r in rs]
        t1 = []
        for r, c in zip(rs, t0):
            e = exp_tails(q, pct(r))
            kept += e is None
            t1.append(e if e is not None else c)
        diffs[i] = score_cdfs(q, t1, 0.0) - score_cdfs(q, t0, 0.0)
        p10 = statistics.median(dict((round(p, 2), x) for p, x in pct(r))[0.1] for r in rs)
        p90 = statistics.median(dict((round(p, 2), x) for p, x in pct(r))[0.9] for r in rs)
        if not p10 <= q["outcome"] <= p90:
            outside.append(i)
    test = round9.paired(diffs, {i: confirm[i]["cluster"] for i in ids})
    med_out = statistics.median(diffs[i] for i in outside) if outside else None
    return {"batch": batch, "items": len(ids), "draws_keeping_t0": kept, "standardise_path_gap": path_gap, "gain": test,
            "outside_p10_p90": {"n": len(outside), "median_gain": med_out},
            "passes": test["ci95"][0] > 0 and med_out is not None and med_out >= 0,
            "rule": "95% lower bound of the gain above 0 and the median gain over outcomes outside [p10, p90] >= 0"}


# ---------------------------------------------------------------- multiple-choice option floor


def option_floor(probs: list[float], f: float) -> list[float]:
    """Every option at least f; the mass comes proportionally from the options above f."""
    if f <= 0:
        return list(probs)
    if f * len(probs) >= 1:
        raise ValueError(f"floor {f} too high for {len(probs)} options")
    fixed: set[int] = set()
    p = list(probs)
    while True:
        low = {i for i, x in enumerate(p) if x < f} | fixed
        rest = [i for i in range(len(p)) if i not in low]
        total = sum(probs[i] for i in rest)
        scale = (1 - f * len(low)) / total
        p = [f if i in low else probs[i] * scale for i in range(len(p))]
        if low == fixed:
            return p
        fixed = low


def mc_score(q: dict, rows: list[dict], f: float) -> float:
    return sn.mc_baseline(option_floor(round9.pooled_probs(rows, q["options"], "mean"), f), q["outcome"])


def mcfloor_arm(screen_batch: str, confirm_batch: str) -> dict:
    screen, confirm = items("multiple_choice", "screen"), items("multiple_choice", "confirm")
    s_rows, c_rows = round9.batch_rows(screen_batch), round9.batch_rows(confirm_batch)
    s_ids = [i for i in screen if s_rows.get(i)]
    groups = {i: screen[i]["cluster"] for i in s_ids}
    fit = {f: round9.cluster_means({i: mc_score(screen[i], s_rows[i][:1], f) for i in s_ids}, groups) for f in F_GRID}
    f_best = max(F_GRID, key=lambda f: fit[f])
    c_ids = [i for i in confirm if len(c_rows.get(i, [])) >= 2]
    diffs = {i: mc_score(confirm[i], c_rows[i][:3], f_best) - mc_score(confirm[i], c_rows[i][:3], 0.0) for i in c_ids}
    test = round9.paired(diffs, {i: confirm[i]["cluster"] for i in c_ids})
    min_on_outcome = min(round9.pooled_probs(c_rows[i][:3], confirm[i]["options"], "mean")[confirm[i]["outcome"]]
                         for i in c_ids)
    return {"screen": screen_batch, "confirm": confirm_batch, "screen_fit": fit, "f": f_best,
            "confirm_items": len(c_ids), "confirm_gain": test, "passes": f_best > 0 and test["ci95"][0] > 0,
            "lowest_pooled_probability_on_the_outcome": min_on_outcome}


def mcfloor() -> dict:
    return {"template": mcfloor_arm("r9-m0", "r9-mc0"), "mc_noquo": mcfloor_arm("r9-m1", "r9-mc1"),
            "mc_logscore": mcfloor_arm("r9-m2", "r9-mc2"),
            "rule": "the template's confirm gain (floored minus not) has a 95% interval above 0"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["widening", "tails", "mcfloor"])
    args = parser.parse_args()
    result = {"widening": widening, "tails": tails, "mcfloor": mcfloor}[args.step]()
    OUT.mkdir(exist_ok=True)
    path = OUT / f"round9-offline-{args.step}.json"
    path.write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps(result, indent=1, default=str))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
