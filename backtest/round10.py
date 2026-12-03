"""
Round 10 (benchmarks/PLAN-round10.md v2, local): does round 9b's numeric gain survive live bounds? No model calls.

    uv run python -m backtest.round10 sample                   # 2b: the seeded sample (refuses to overwrite)
    uv run python -m backtest.round10 oor                      # 2b: live out-of-range rate from the page reads
    uv run python -m backtest.round10 breakeven --round 9      # 2a on round 9's numeric confirmation
    uv run python -m backtest.round10 breakeven --round 9b     # 2a on round 9b (after it resolves, Dec 14)
    uv run python -m backtest.round10 rule                     # the pre-registered transfer rule (needs both)

2a. num11 + floor gains on items that resolve inside the range and loses on items that resolve outside it. With
in-range mean gain d_in > 0 and out-of-range mean gain d_out < 0, the expected gain at an out-of-range share r is
(1 - r) d_in + r d_out, which is zero at the break-even share r* = d_in / (d_in - d_out). Item means, not cluster
means; the interval resamples whole T-date clusters (seeded bootstrap).

2b. A seeded sample of 60 resolved continuous and discrete questions (backtest/data/round10-oor-sample.json, drawn
from the Nov 27 snapshot, stratified by season) whose resolution was read from each public question page in the
built-in browser on Dec 1 (backtest/data/round10-oor-reads.jsonl: the page's "Result" line). A question resolved
outside its range when the page says "More than" or "Less than" the bound (discrete questions) or shows a value
beyond a bound (continuous questions). Annulled questions are left out (they
aren't scored). Exact (Clopper-Pearson) 95% interval.

Rule (plan section 2, written before round 9b resolves): if round 9b passes but the live rate's point estimate is
above round 9b's break-even, report that the gain may not transfer and recommend keeping the template; otherwise
round 9b's decision stands.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from backtest import round5, round9, round9b

DATA = round5.DATA
SAMPLE = DATA / "round10-oor-sample.json"
READS = DATA / "round10-oor-reads.jsonl"
OUT = round5.OUT
FLOOR = round9b.FLOOR
BOOT = 10_000
SEED = 20261201

_SCALE = {"k": 1e3, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}
_VALUE = re.compile(r"^(?P<side>More than |Less than )?(?P<num>-?\d+(?:\.\d+)?)(?P<suffix>[kKMBT])?(?:\b|%|\s|$)")


def read_result(text: str) -> dict:
    """The page's Result line: annulled, beyond a bound ("More than" / "Less than"), or a value."""
    t = text.strip()
    if re.match(r"(?i)annulled|ambiguous", t):
        return {"status": "annulled"}
    m = _VALUE.match(t)
    if not m:
        return {"status": "unreadable", "text": t}
    value = float(m["num"]) * _SCALE.get(m["suffix"] or "", 1.0)
    side = {"More than ": "above", "Less than ": "below"}.get(m["side"] or "", None)
    return {"status": "beyond" if side else "value", "side": side, "value": value}


SNAPSHOT = DATA / "closed-2026-11-27.json"
ALLOCATION = {"spring-aib-2026": 26, "summer-futureeval-2026": 29, "fall-futureeval-2026": 5}


def draw_sample(snapshot: Path = SNAPSHOT, seed: str = "round10-oor", allocation: dict = ALLOCATION) -> dict:
    """The 2b sample: resolved continuous and discrete questions per season, sorted by question id, then
    random.Random(seed).sample per season in the allocation's order (proportional to the pools 101/113/19)."""
    d = json.loads(snapshot.read_text())
    pool: dict[str, list] = {}
    for q in d["questions"]:
        x = q["data"]
        if q["kind"] in ("NumericQuestion", "DiscreteQuestion") and x["state"] == "resolved":
            pool.setdefault(q["tournament"], []).append(q)
    rng = random.Random(seed)
    sample = []
    for t, k in allocation.items():
        for q in rng.sample(sorted(pool[t], key=lambda q: q["data"]["id_of_question"]), k):
            x = q["data"]
            sample.append({"tournament": t, "kind": q["kind"], "question_id": x["id_of_question"],
                           "post_id": x["id_of_post"], "url": x["page_url"], "title": x["question_text"],
                           "lower_bound": x["lower_bound"], "upper_bound": x["upper_bound"],
                           "open_lower_bound": x["open_lower_bound"], "open_upper_bound": x["open_upper_bound"],
                           "zero_point": x.get("zero_point"), "unit": x.get("unit_of_measure")})
    return {"plan": "benchmarks/PLAN-round10.md v2, section 2b", "seed": seed,
            "pool_sizes": {t: len(v) for t, v in pool.items()}, "allocation": allocation,
            "snapshot": "backtest/data/" + snapshot.name, "items": sample}


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact binomial interval by bisection on the binomial tail (no scipy)."""
    def tail_ge(p: float) -> float:  # P(X >= k)
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))

    def tail_le(p: float) -> float:  # P(X <= k)
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(0, k + 1))

    def solve(f, target: float, increasing: bool) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2
            if (f(mid) < target) == increasing:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    lower = 0.0 if k == 0 else solve(tail_ge, alpha / 2, increasing=True)
    upper = 1.0 if k == n else solve(tail_le, alpha / 2, increasing=False)
    return lower, upper


def side_of(value: float, item: dict) -> str | None:
    """'below' or 'above' when a read value lies outside the question's range, else None. Continuous questions
    show the actual value even when it lies beyond a bound (post 42099: 17.299648M against an upper bound of
    17M); discrete questions show "More than" / "Less than". Every in-range value in the sample matched its
    bounds at face value (the page's k/M/B suffixes applied)."""
    if value < item["lower_bound"]:
        return "below"
    if value > item["upper_bound"]:
        return "above"
    return None


def oor(sample_path: Path = SAMPLE, reads_path: Path = READS) -> dict:
    sample = json.loads(sample_path.read_text())
    items = sample["items"]
    reads = {r["i"]: r for r in map(json.loads, reads_path.read_text().splitlines())}
    if sorted(reads) != list(range(len(items))):
        raise SystemExit(f"reads cover {len(reads)} of {len(items)} sample items")
    rows = []
    for i, item in enumerate(items):
        read = reads[i]
        if read["path"].strip("/").split("/")[-1] != str(item["post_id"]):
            raise SystemExit(f"item {i}: read {read['path']} doesn't match post {item['post_id']}")
        r = read_result(read["result"])
        row = {"i": i, "tournament": item["tournament"], "kind": item["kind"], "post_id": item["post_id"],
               "result": read["result"], **r}
        if r["status"] == "beyond":
            open_side = item["open_upper_bound"] if r["side"] == "above" else item["open_lower_bound"]
            row["open_side"] = bool(open_side)
        elif r["status"] == "value":
            side = side_of(r["value"], item)
            if side:
                open_side = item["open_upper_bound"] if side == "above" else item["open_lower_bound"]
                row.update(status="beyond", side=side, open_side=bool(open_side), shown_as="value")
        rows.append(row)
    scored = [r for r in rows if r["status"] in ("value", "beyond")]
    beyond = [r for r in scored if r["status"] == "beyond"]
    n, k = len(scored), len(beyond)
    by_season = {}
    for t in sorted({r["tournament"] for r in rows}):
        s = [r for r in scored if r["tournament"] == t]
        by_season[t] = {"scored": len(s), "beyond": sum(r["status"] == "beyond" for r in s),
                        "annulled": sum(r["status"] == "annulled" for r in rows if r["tournament"] == t)}
    by_kind = {}
    for kind in sorted({r["kind"] for r in rows}):
        s = [r for r in scored if r["kind"] == kind]
        by_kind[kind] = {"scored": len(s), "beyond": sum(r["status"] == "beyond" for r in s)}
    cont = [r for r in scored if r["kind"] == "NumericQuestion"]
    k_cont = sum(r["status"] == "beyond" for r in cont)
    return {"sample": str(sample_path.name), "seed": sample["seed"], "drawn": len(items),
            "annulled": sum(r["status"] == "annulled" for r in rows),
            "unreadable": [r["i"] for r in rows if r["status"] == "unreadable"],
            "scored": n, "beyond": k, "rate": k / n if n else None, "ci95_exact": clopper_pearson(k, n) if n else None,
            # num11 and the floor apply to continuous questions only (ckai_bot.py, numeric_tails.py); the rule
            # uses the pooled rate above (pre-registered, and more cautious here)
            "continuous": {"scored": len(cont), "beyond": k_cont, "rate": k_cont / len(cont) if cont else None,
                           "ci95_exact": clopper_pearson(k_cont, len(cont)) if cont else None},
            "beyond_items": [{"i": r["i"], "post_id": r["post_id"], "result": r["result"], "side": r["side"],
                              "open_side": r["open_side"]} for r in beyond],
            "by_season": by_season, "by_kind": by_kind, "rows": rows}


def round_inputs(which: str) -> tuple[str, str, Path]:
    if which == "9":
        return "r9-nc0", "r9-nc1", round9.OUTCOMES
    if which == "9b":
        return "r9b-t0", "r9b-t1", round9b.OUTCOMES
    raise SystemExit(f"unknown round {which}")


def breakeven(which: str, floor: float = FLOOR, pool: str = "median", k: int = 3, boot: int = BOOT) -> dict:
    """Per-item gains of the arm (num11 + floor) over the control (template + floor), as round 9b scores them,
    split by whether the outcome fell inside the range."""
    control, arm, outcomes = round_inputs(which)
    meta = json.loads(outcomes.read_text())
    c_rows, a_rows = round9.batch_rows(control), round9.batch_rows(arm)
    need = max(1, -(-k // 2))
    qs = [q for q in meta["questions"] if q["role"] == "primary" and q["outcome"] is not None
          and q.get("question_type", "numeric") == "numeric"
          and len(c_rows.get(q["id"], [])) >= need and len(a_rows.get(q["id"], [])) >= need]
    if not qs:
        raise SystemExit(f"no scorable items for round {which} (unresolved, or no forecasts)")
    rows = []
    for q in qs:
        c = round9b.item_score(q, c_rows[q["id"]][:k], floor, pool)
        a = round9b.item_score(q, a_rows[q["id"]][:k], floor, pool)
        inside = q["lower_bound"] <= q["outcome"] <= q["upper_bound"]
        rows.append({"id": q["id"], "cluster": q["cluster"], "inside": inside, "gain": a - c})

    def estimate(rs: list[dict]) -> dict:
        ins = [r["gain"] for r in rs if r["inside"]]
        outs = [r["gain"] for r in rs if not r["inside"]]
        d_in = statistics.fmean(ins) if ins else None
        d_out = statistics.fmean(outs) if outs else None
        r_star = None
        if d_in is not None and d_out is not None and d_in > 0 > d_out:
            r_star = d_in / (d_in - d_out)
        elif d_in is not None and d_in <= 0:
            r_star = 0.0  # no gain even in range
        elif d_out is not None and d_out >= 0:
            r_star = 1.0  # no loss out of range
        return {"n_in": len(ins), "n_out": len(outs), "d_in": d_in, "d_out": d_out, "breakeven_rate": r_star,
                "observed_rate": len(outs) / len(rs)}

    point = estimate(rows)
    by_cluster: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cluster[r["cluster"]].append(r)
    clusters = sorted(by_cluster)
    rng = random.Random(SEED)
    draws, undefined, capped = [], 0, 0
    for _ in range(boot):
        rs = [r for c in (rng.choice(clusters) for _ in clusters) for r in by_cluster[c]]
        e = estimate(rs)
        if e["breakeven_rate"] is None:
            undefined += 1
        else:
            draws.append(e["breakeven_rate"])
            capped += e["breakeven_rate"] == 1.0
    draws.sort()
    ci = [draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1]] if draws else None
    return {"round": which, "control": control, "arm": arm, "floor": floor, "pool": pool, "k": k,
            "items": len(rows), "clusters": len(clusters), **point,
            "bootstrap": {"draws": boot, "ci95": ci, "undefined_draws": undefined, "seed": SEED,
                          # resamples where out-of-range items didn't lose on average are set to 1.0 (no
                          # out-of-range share makes the arm lose), so an upper end of 1.0 is a cap, not an estimate
                          "share_at_cap": capped / boot}}


def rule(oor_result: dict, be: dict, round9b_passes: bool | None) -> dict:
    """round9b_passes: True, False (failed or "scored": false), or None (no score file yet)."""
    rate, r_star = oor_result["rate"], be["breakeven_rate"]
    if round9b_passes is None:
        verdict = "round 9b not scored yet"
    elif not round9b_passes:
        verdict = "round 9b failed or wasn't scored: the template stays (the transfer check doesn't apply)"
    elif r_star is None:
        verdict = ("round 9b passed with no out-of-range outcomes, so it gives no break-even and no evidence of "
                   "out-of-range losses: round 9b's decision stands (round 9's break-even is the reference)")
    elif rate > r_star:
        verdict = "round 9b passed, but the live out-of-range rate is above the break-even: the gain may not transfer; recommend keeping the template"
    else:
        verdict = "round 9b passed and the live out-of-range rate is below the break-even: round 9b's decision stands"
    return {"live_rate": rate, "live_ci95": oor_result["ci95_exact"], "breakeven_rate": r_star,
            "breakeven_ci95": be["bootstrap"]["ci95"], "round": be["round"], "verdict": verdict}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["sample", "oor", "breakeven", "rule"])
    parser.add_argument("--round", default="9", choices=["9", "9b"])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.step == "sample":  # reproduces the saved sample; never overwrites it
        drawn = draw_sample()
        if SAMPLE.exists():
            same = json.loads(SAMPLE.read_text())["items"] == drawn["items"]
            raise SystemExit(f"{SAMPLE.name} exists; a fresh draw {'matches' if same else 'DIFFERS FROM'} it")
        SAMPLE.write_text(json.dumps(drawn, indent=1))
        print(f"wrote {SAMPLE} ({len(drawn['items'])} items)")
        return
    if args.step == "oor":
        result = oor()
        path = OUT / "round10-oor.json"
    elif args.step == "breakeven":
        result = breakeven(args.round)
        path = OUT / f"round10-breakeven-r{args.round}.json"
    else:
        o = json.loads((OUT / "round10-oor.json").read_text())
        be_path = OUT / "round10-breakeven-r9b.json"
        if not be_path.exists():
            raise SystemExit("run `breakeven --round 9b` first (after round 9b resolves)")
        be = json.loads(be_path.read_text())
        scored = OUT / f"round9b-r9b-t0-vs-r9b-t1-f{FLOOR}-median-k3.json"
        passes = None
        if scored.exists():
            primary = json.loads(scored.read_text())
            passes = bool(primary.get("scored")) and bool(primary.get("passes"))
        result = rule(o, be, passes)
        path = OUT / "round10-transfer-rule.json"
    path.write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1, default=str))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
