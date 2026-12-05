"""Exploratory, no model calls: pool a question's binary draws by the mean of their log-odds (BINARY_POOL=logodds,
pooling.py) instead of the median the live bot uses, rescored on batches already saved.

    uv run python -m backtest.explore_pooling BATCH [--k 5]                 # within one batch: its first k draws
    uv run python -m backtest.explore_pooling --across B1,B2[,...] [--k 3]  # an ensemble: each batch's first k
                                                                            #   draws, pooled together

Within one batch, the draws come from one model, as in a single-model bot. Across batches (one batch per model,
for example an Opus run and a Sonnet run on the same questions), the pooled draws come from several models, as in
the live bot with FORECASTER_MODELS set: all k x batches draws go into one pool, as the bot pools all of a
question's draws (not a median of per-model medians, which score.py --ensemble scores).

Reported per pool (median, logodds, and the plain mean for shape): mean log loss and Brier. Paired gains of
logodds over median (positive: logodds better), per question, with score.py's cluster bootstrap and its t-test on
cluster means, and split by how much the draws disagree (terciles of the draws' log-odds spread; exploratory).

Stated before any batch was scored (Dec 5): log loss is the primary measure, because the tournament's scores are
log-based. This screen can only recommend a confirmation run, never adoption: it recommends one if the log gain's
95% bootstrap interval is above 0 and the Brier gain is not negative. A confirmation run is a fresh batch (new
questions or new dates) scored the same way, with the comparison fixed in a plan before it runs.

Questions come from backtest/data/questions.json (or --dataset); outputs go to backtest/out/ and are never
overwritten.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pooling  # noqa: E402
from backtest import score  # noqa: E402

POOLS = ("median", "logodds", "mean")


def pooled(draws: list[float], method: str) -> float:
    if method == "mean":
        return min(max(statistics.fmean(draws), pooling.CLIP[0]), pooling.CLIP[1])
    return pooling.pool_binary(draws, method)


def draws_within(preds: dict[str, list[float]], k: int) -> dict[str, list[float]]:
    """Each question's first k draws, for questions with at least k."""
    return {i: v[:k] for i, v in preds.items() if len(v) >= k}


def draws_across(batch_preds: list[dict[str, list[float]]], k: int) -> dict[str, list[float]]:
    """Per question, every batch's first k draws together; only questions every batch has k draws for."""
    ids = set.intersection(*(set(i for i, v in p.items() if len(v) >= k) for p in batch_preds))
    return {i: [x for p in batch_preds for x in p[i][:k]] for i in sorted(ids)}


def spread(draws: list[float]) -> float:
    """Standard deviation of the draws' log-odds (0 when they agree)."""
    return statistics.pstdev(pooling.logit(p) for p in draws)


def analyse(questions: list[dict], draws: dict[str, list[float]]) -> dict:
    full = [dict(q) for q in questions if q["id"] in draws]
    if len(full) < 2:
        raise ValueError("fewer than 2 questions with enough draws")
    groups = score.clusters(full)
    y = {q["id"]: q["outcome"] for q in full}
    ids = [q["id"] for q in full]
    p = {m: {i: pooled(draws[i], m) for i in ids} for m in POOLS}
    log = {m: {i: score.log_score(p[m][i], y[i]) for i in ids} for m in POOLS}
    brier = {m: {i: score.brier(p[m][i], y[i]) for i in ids} for m in POOLS}

    def gain(table: dict, sel: list[str]) -> dict:
        diffs = {i: table["median"][i] - table["logodds"][i] for i in sel}
        mean, lo, hi, pv = score.group_bootstrap(diffs, groups)
        out = {"n": len(sel), "mean": mean, "ci95": [lo, hi], "p": pv}
        if len({groups[i] for i in sel}) >= 2:
            tm, tlo, thi, tp = score.cluster_t(diffs, groups)
            out["cluster_t"] = {"mean_of_cluster_means": tm, "ci95": [tlo, thi], "p": tp}
        return out

    log_gain, brier_gain = gain(log, ids), gain(brier, ids)
    s = {i: spread(draws[i]) for i in ids}
    order = sorted(ids, key=lambda i: s[i])
    thirds = [order[: len(order) // 3], order[len(order) // 3: 2 * len(order) // 3], order[2 * len(order) // 3:]]
    by_spread = {}
    for name, sel in zip(("agree", "middle", "disagree"), thirds):
        if sel:
            by_spread[name] = {
                "n": len(sel),
                "max_logodds_sd": max(s[i] for i in sel),
                "log_gain": statistics.fmean(log["median"][i] - log["logodds"][i] for i in sel),
                "brier_gain": statistics.fmean(brier["median"][i] - brier["logodds"][i] for i in sel),
            }
    return {
        "questions": len(ids),
        "clusters": len(set(groups.values())),
        "draws_per_question": sorted({len(draws[i]) for i in ids}),
        "yes_rate": statistics.fmean(y.values()),
        "log_loss": {m: statistics.fmean(log[m].values()) for m in POOLS},
        "brier": {m: statistics.fmean(brier[m].values()) for m in POOLS},
        "mean_abs_logodds_minus_median": statistics.fmean(abs(p["logodds"][i] - p["median"][i]) for i in ids),
        "log_gain_logodds_over_median": log_gain,
        "brier_gain_logodds_over_median": brier_gain,
        "by_draw_spread_exploratory": by_spread,
        "rule": "screen only: recommend a confirmation run if the log gain's 95% interval is above 0 and the "
                "Brier gain is not negative",
        "recommend_confirmation_run": log_gain["ci95"][0] > 0 and brier_gain["mean"] >= 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("batch", nargs="?")
    parser.add_argument("--across", help="comma-separated batches, one per model")
    parser.add_argument("--k", type=int, default=None, help="draws per batch (default 5 within, 3 across)")
    parser.add_argument("--dataset", help="question list file (default backtest/data/questions.json)")
    args = parser.parse_args()
    if bool(args.batch) == bool(args.across):
        parser.error("give one batch, or --across with two or more")
    if args.dataset:
        score.QUESTIONS = Path(args.dataset).resolve()
    if args.across:
        names = args.across.split(",")
        if len(names) < 2:
            parser.error("--across needs at least two batches")
        k = args.k or 3
        loaded = [score.load([b]) for b in names]
        if len({m["sha256"] for m, _, _ in loaded}) != 1:
            sys.exit("the batches were run on different question lists")
        meta, questions = loaded[0][0], [q for q in loaded[0][1]]
        seen = {q["id"] for q in questions}
        for _, qs, _ in loaded[1:]:
            questions += [q for q in qs if q["id"] not in seen]
            seen |= {q["id"] for q in qs}
        draws = draws_across([p for _, _, p in loaded], k)
        label = f"across-{'+'.join(names)}-k{k}"
    else:
        k = args.k or 5
        meta, questions, preds = score.load([args.batch])
        draws = draws_within(preds, k)
        label = f"{args.batch}-k{k}"
    if not draws:
        sys.exit(f"no question has {k} draws (check --k)")
    dest = score.OUT / f"explore-pooling-{label}.json"
    if dest.exists():
        sys.exit(f"{dest} exists; outputs are never overwritten")
    result = analyse(questions, draws)
    result.update(k=k, batches=args.across.split(",") if args.across else [args.batch],
                  questions_sha256=meta["sha256"], exploratory=True)
    score.OUT.mkdir(exist_ok=True)
    dest.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({key: result[key] for key in ("questions", "clusters", "log_loss", "brier",
                                                   "log_gain_logodds_over_median",
                                                   "recommend_confirmation_run")}, indent=1))
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
