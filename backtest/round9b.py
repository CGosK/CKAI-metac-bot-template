"""
Round 9b: a fresh-dates check of 11 percentiles + a tail floor (benchmarks/PLAN-round9-confirm2.md).

    uv run python -m backtest.round9b build      # public data requests, no model calls; writes data/round9b-items.json
    uv run python -m backtest.round9b resolve    # on or after the items' resolve date; writes data/round9b-outcomes.json
    uv run python -m backtest.round9b score --control r9b-t0 --arm r9b-t1   # no model calls or requests

build: round 9's builder (round9.build) on fresh dates: every Monday, Tuesday, Thursday and Friday from 2026-10-12
to 2026-10-30, horizon 30 days only (plan v2: the live horizon), PER primaries and 1 backup per date, k = 3, no
multiple-choice twins. The arms run with the data block on (--data-block ours).

score: both batches through the live bot's path: each item's forecasts (their library CDFs, row["cdf"]) pooled by
pointwise median and standardised (NumericReport.aggregate_predictions), then numeric_tails.apply_floor at FLOOR
(the function CkaiBot calls for NUMERIC_TAIL_FLOOR), scored in Metaculus baseline points, paired arm minus
control, mean of T-date cluster means, cluster t-test. Pass (the plan's one test): the 95% interval above 0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import data_research as dr
from backtest import round5, round6, round9, score
from backtest import scoring_numeric as sn

DATA = round5.DATA
ITEMS = DATA / "round9b-items.json"
OUTCOMES = DATA / "round9b-outcomes.json"
FIRST_T, LAST_T = date(2026, 10, 12), date(2026, 10, 30)
RESOLVE_BY = date(2026, 12, 14)
HORIZONS = (30,)
T_DATES = [FIRST_T + timedelta(days=d) for d in range((LAST_T - FIRST_T).days + 1)
           if (FIRST_T + timedelta(days=d)).weekday() in (0, 1, 3, 4)]
VINTAGE_MAX = max(round6.VINTAGE_DAYS.values())
PER, BACKUPS = 18, 1
FLOOR = 0.03
PLAN = "PLAN-round9-confirm2.md"


def horizons_for(t_date: date) -> tuple[int, ...]:
    """30 days, when the last vintage exists by RESOLVE_BY (true for every T date)."""
    return tuple(h for h in HORIZONS if t_date + timedelta(days=h + VINTAGE_MAX) <= RESOLVE_BY)


def resolve_from(questions: list[dict]) -> date:
    """The day after the last item's vintage (round6.observe reads the vintage VINTAGE_DAYS after the due date)."""
    return max(date.fromisoformat(q["resolution_date"]) + timedelta(days=round6.VINTAGE_DAYS[q["frequency"]])
               for q in questions) + timedelta(days=1)


def build(http) -> dict:
    meta = round9.build(http, t_dates=T_DATES, horizons_for=horizons_for, per=PER, backups=BACKUPS,
                        salt="round9b", id_prefix="r9b", split_fn=lambda t: "fresh", mc_twins=False, round_no=10,
                        plan=PLAN)
    meta["resolve_from"] = resolve_from(meta["questions"]).isoformat()
    meta["floor"] = FLOOR
    return meta


def resolve(http) -> dict:
    meta = json.loads(ITEMS.read_text())
    if date.today() < date.fromisoformat(meta["resolve_from"]):
        sys.exit(f"resolve runs on or after {meta['resolve_from']} (the last vintage exists then)")
    fresh, cache, out, transient = dr.PoliteHttp(), {}, [], []
    for q in meta["questions"]:
        try:
            r = round6.observe(q, http, fresh, cache)
        except dr.DataTransient as exc:
            transient.append(f"{q['id']} {dr.redact(str(exc))[:120]}")
            continue
        out.append({**q, "outcome": r.get("obs_value"), "resolution": r})
    if transient:
        sys.exit(f"{len(transient)} transient fetch errors; nothing written, rerun resolve. First: {transient[0]}")
    return {**{k: v for k, v in meta.items() if k != "questions"},
            "items_file_sha256": hashlib.sha256(ITEMS.read_bytes()).hexdigest(),
            "resolved_on": date.today().isoformat(), "questions": out}


# ---------------------------------------------------------------- score


def live_question(q: dict):
    from forecasting_tools import NumericQuestion

    return NumericQuestion(question_text=q["question"], page_url=f"backtest:{q['id']}", upper_bound=q["upper_bound"],
                           lower_bound=q["lower_bound"], open_upper_bound=True, open_lower_bound=True,
                           zero_point=None, cdf_size=201, unit_of_measure=q.get("units") or None)


def live_cdf(q: dict, rows: list[dict], floor: float, pool: str = "median") -> list[float]:
    """What the bot would submit from these forecasts: pooled (library aggregation), then the tail floor."""
    import numeric_tails
    from forecasting_tools.data_models.numeric_report import NumericDistribution, Percentile

    question = live_question(q)
    xs = [q["lower_bound"] + (q["upper_bound"] - q["lower_bound"]) * i / 200 for i in range(201)]
    agg = statistics.median if pool == "median" else statistics.fmean
    heights = [agg(col) for col in zip(*(r["cdf"] for r in rows))]
    pooled = NumericDistribution.from_question([Percentile(value=x, percentile=h) for x, h in zip(xs, heights)],
                                               question)
    final = numeric_tails.apply_floor(pooled, question, floor)
    return [p.percentile for p in final.get_cdf()]


def item_score(q: dict, rows: list[dict], floor: float, pool: str = "median") -> float:
    return sn.numeric_baseline(live_cdf(q, rows, floor, pool), q["outcome"], q["lower_bound"], q["upper_bound"])


def week(q: dict) -> str:
    return str((date.fromisoformat(q["cluster"]) - FIRST_T).days // 7)


def compare(control: str, arm: str, floor: float = FLOOR, pool: str = "median", k: int = 3,
            outcomes: Path = OUTCOMES) -> dict:
    meta = json.loads(outcomes.read_text())
    qs = {q["id"]: q for q in meta["questions"] if q["role"] == "primary" and q["outcome"] is not None}
    unresolved = sum(1 for q in meta["questions"] if q["role"] == "primary" and q["outcome"] is None)
    c_rows, a_rows = round9.batch_rows(control), round9.batch_rows(arm)
    # As the live bot: an item counts when at least half its draws succeeded (required_successful_predictions
    # 0.5), and its successful draws are pooled.
    need = max(1, -(-k // 2))
    c_missing = sorted(i for i in qs if len(c_rows.get(i, [])) < need)
    a_missing = sorted(i for i in qs if len(a_rows.get(i, [])) < need)
    c_short = sum(1 for i in qs if need <= len(c_rows.get(i, [])) < k)
    a_short = sum(1 for i in qs if need <= len(a_rows.get(i, [])) < k)
    result = {"control": control, "arm": arm, "floor": floor, "pool": pool, "k": k, "min_draws": need,
              "items": len(qs), "unresolved_items": unresolved, "control_missing": c_missing, "arm_missing": a_missing,
              "items_with_fewer_draws": {"control": c_short, "arm": a_short}}
    problems = round9.launch_problems(control, arm)
    shares = {name: len(m) / len(qs) for name, m in (("control", c_missing), ("arm", a_missing))} if qs else {}
    for name, share in shares.items():
        if share > round9.FAIL_SHARE:
            problems.append(f"{name} parse failures {share:.1%} > {round9.FAIL_SHARE:.0%}")
    if problems:
        return {**result, "scored": False, "why": "; ".join(problems)}
    common = [i for i in qs if i not in c_missing and i not in a_missing]
    ctl = {i: item_score(qs[i], c_rows[i][:k], floor, pool) for i in common}
    ours = {i: item_score(qs[i], a_rows[i][:k], floor, pool) for i in common}
    diffs = {i: ours[i] - ctl[i] for i in common}
    by_date = {i: qs[i]["cluster"] for i in common}
    primary = round9.paired(diffs, by_date)
    out_of_range = [i for i in common if not qs[i]["lower_bound"] <= qs[i]["outcome"] <= qs[i]["upper_bound"]]
    by_h = defaultdict(list)
    for i in common:
        by_h[qs[i]["horizon_days"]].append(diffs[i])
    return {**result, "scored": True, "used": len(common), "clusters": len(set(by_date.values())),
            "control_mean": round9.cluster_means(ctl, by_date), "arm_mean": round9.cluster_means(ours, by_date),
            **primary, "passes": primary["ci95"][0] > 0,
            "by_week": round9.paired(diffs, {i: week(qs[i]) for i in common}),
            "out_of_range": {"n": len(out_of_range),
                             "mean_gain": statistics.fmean(diffs[i] for i in out_of_range) if out_of_range else None},
            "by_horizon": {h: {"n": len(v), "mean_gain": statistics.fmean(v)} for h, v in sorted(by_h.items())}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["build", "resolve", "score"])
    parser.add_argument("--control")
    parser.add_argument("--arm")
    parser.add_argument("--floor", type=float, default=FLOOR)
    parser.add_argument("--pool", choices=["median", "mean"], default="median")
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    if args.step == "score":
        if not (args.control and args.arm):
            parser.error("score needs --control and --arm")
        result = compare(args.control, args.arm, args.floor, args.pool, args.k)
        round5.OUT.mkdir(exist_ok=True)
        path = round5.OUT / f"round9b-{args.control}-vs-{args.arm}-f{args.floor}-{args.pool}-k{args.k}.json"
        path.write_text(json.dumps(result, indent=1, default=str))
        print(json.dumps({k: v for k, v in result.items() if not k.endswith("_missing")}, indent=1, default=str))
        return
    import dotenv

    dotenv.load_dotenv(Path(__file__).resolve().parent.parent / ".env")  # FRED_API_KEY; never printed
    http = dr.PoliteHttp(cache=dr.CACHE_DIR)
    path = ITEMS if args.step == "build" else OUTCOMES
    if path.exists():
        sys.exit(f"{path} exists; item lists are never overwritten.")
    try:
        result = build(http) if args.step == "build" else resolve(http)
    except dr.DataAuthError as exc:
        sys.exit(f"stopped: the data source refused the key or it is missing: {dr.redact(str(exc))}")
    path.write_text(json.dumps(result, indent=1, default=str))
    qs = result["questions"]
    print(f"wrote {len(qs)} items to {path} (requests {http.requests}, cache hits {http.cache_hits})")
    print(json.dumps(Counter((q["role"], q["horizon_days"]) for q in qs).most_common()))


if __name__ == "__main__":
    main()
