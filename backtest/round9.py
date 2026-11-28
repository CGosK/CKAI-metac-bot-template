"""
Round 9: the technique screen's numeric and multiple-choice set (benchmarks/PLAN-technique-screen.md).

    uv run python -m backtest.round9 build      # public data requests (FRED via ALFRED, DBnomics), no model calls
    uv run python -m backtest.round9 resolve    # once the last vintage exists (today >= RESOLVE_FROM)
    uv run python -m backtest.round9 score --kind numeric --control r9-n0 --arms r9-n1,r9-n2 --split screen

build: round 6 and 7's series pool, exclusions and question rules (round7.py) on new dates: every weekday from
2026-08-03 to 2026-10-09 except Wednesdays (round 7's), horizons 7 and 30 days, k = 3 only, 3 numeric questions and
1 backup per (T, horizon) by round 7's greedy hash walk, and a 4-option multiple-choice twin of every numeric
primary (round7.mc_options). Each item records its split: alternating weeks, screen (even weeks from Aug 3) or
confirm (odd weeks). Writes data/round9-items.json (never overwritten).

resolve: round6.observe for every item (same vintages: 7 days after the due date for daily series, 14 for weekly);
writes data/round9-outcomes.json (never overwritten).

score: per item, Metaculus's baseline score (log-based; scoring_numeric.py) of each arm's forecast; paired with
the control; the mean of T-date cluster means and a cluster t-test (score.cluster_t, df = dates - 1). With k > 1
saved forecasts per item, the forecasts are pooled as the live bot does (numeric: pointwise median CDF; multiple
choice: mean probabilities) unless --pool says otherwise. Writes out/round9-<kind>-<split>-<control>.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import data_research as dr
from backtest import fetch, round5, round6, round7, score
from backtest import scoring_numeric as sn

DATA = round5.DATA
ITEMS = DATA / "round9-items.json"
OUTCOMES = DATA / "round9-outcomes.json"
FIRST_T = date(2026, 8, 3)  # a Monday
T_DATES = [FIRST_T + timedelta(days=d) for d in range(0, 70) if (FIRST_T + timedelta(days=d)).weekday() in (0, 1, 3, 4)]
KS = (3,)
PER_T_H, BACKUPS = 3, 1
VINTAGE_MAX = max(round6.VINTAGE_DAYS.values())
RESOLVE_FROM = max(T_DATES) + timedelta(days=max(round6.HORIZONS) + VINTAGE_MAX + 1)


def split_of(t_date: date) -> str:
    """Alternating weeks from Aug 3: even weeks screen, odd weeks confirm."""
    return "screen" if ((t_date - FIRST_T).days // 7) % 2 == 0 else "confirm"


def r9_id(r7_id: str, kind: str) -> str:
    return hashlib.sha256(f"r9|{kind}|{r7_id}".encode()).hexdigest()[:16]


def walk(candidates: list[dict]) -> tuple[list[dict], list[dict]]:
    """round7.walk with round 9's counts: 3 primaries at k = 3, then 1 backup; one series per question, family cap."""
    prim, back, used, fam = [], [], set(), Counter()
    for c in candidates:
        if not c["ok"] or c["key"] in used or fam[c["family"]] >= round6.FAMILY_CAP:
            continue
        if len(prim) < PER_T_H:
            prim.append(c)
        elif len(back) < BACKUPS:
            back.append(c)
        else:
            break
        used.add(c["key"])
        fam[c["family"]] += 1
    return prim, back


def build(http) -> dict:
    meta = round5.load_items(round5.DEFAULT_ITEMS)
    items = meta["questions"]
    keys = sorted({(q["source"], q["series_id"]) for q in items})
    backgrounds = round6.background_for(items)
    fetched, excluded, questions = {}, defaultdict(Counter), []

    def series(source, sid, t_date):
        k = (source, sid, t_date)
        if k not in fetched:
            freeze = datetime(t_date.year, t_date.month, t_date.day, tzinfo=timezone.utc)
            try:
                fetched[k] = dr.series_for(source, sid, freeze, http)
            except dr.DataTransient:
                raise
            except dr.DataUnavailable as exc:
                fetched[k] = exc
        return fetched[k]

    def candidate(source, sid, t_date, h, k):
        key = f"{source}:{sid}"
        if source == "dbnomics" and dr.dbnomics_id(sid)[:2] not in round6.DBNOMICS_DATASETS:
            excluded[key]["dbnomics dataset outside the rarely-revised daily set"] += 1
            return None
        s = series(source, sid, t_date)
        if isinstance(s, Exception):
            excluded[key][f"unavailable: {type(s).__name__}"] += 1
            return None
        st = round7.stats(s.rows, h)
        freq = round6.frequency(s.rows)
        why = round7.exclusion(source, sid, s.name, freq, st, t_date)
        if why:
            excluded[key][why] += 1
        units = s.units or ("degrees Celsius" if s.name.startswith("Degree Celsius") else "value")
        return {"key": key, "source": source, "series_id": sid, "name": s.name, "units": units,
                "family": round6.family(source, sid, s.name), "k": k, "ok": why is None, "freq": freq, "st": st}

    for t_date in T_DATES:
        for h in round6.HORIZONS:
            cands = sorted(((s, sid, k) for s, sid in keys for k in KS),
                           key=lambda c: hashlib.sha256(f"round9:{t_date}{h}{c[0]}:{c[1]}{c[2]}".encode()).hexdigest())
            seen = []
            for source, sid, k in cands:
                c = candidate(source, sid, t_date, h, k)
                if c:
                    seen.append(c)
                prim, back = walk(seen)
                if len(prim) == PER_T_H and len(back) == BACKUPS:
                    break
            prim, back = walk(seen)
            if len(prim) != PER_T_H or len(back) != BACKUPS:
                raise SystemExit(f"build check failed: T {t_date} h {h} has {len(prim)} numeric and {len(back)} "
                                 "backups; nothing written")
            bg = backgrounds.get
            for role, chosen in (("primary", prim), ("backup", back)):
                for rank, c in enumerate(chosen):
                    q = round7.numeric_question(c, t_date, h, role, rank, bg(c["key"], ""))
                    questions.append({**q, "id": r9_id(q["id"], "numeric"), "split": split_of(t_date)})
                    if role == "primary":
                        m = round7.mc_question(c, t_date, h, bg(c["key"], ""))
                        questions.append({**m, "id": r9_id(m["id"], "mc"), "role": "primary", "rank": rank,
                                          "split": split_of(t_date)})
            print(f"T {t_date} ({split_of(t_date)}) h {h}: {len(prim)} numeric + MC twins, {len(back)} backup "
                  f"(requests {http.requests}, cache hits {http.cache_hits})", flush=True)
    return {"round": 9, "plan": "PLAN-technique-screen.md", "self_made": True,
            "dataset_commit": meta["dataset_commit"], "freeze_from": "2026-08-01",
            "source_items_sha256": meta["sha256"],
            "data_research_sha256": hashlib.sha256(Path(dr.__file__).read_bytes()).hexdigest(),
            "t_dates": [d.isoformat() for d in T_DATES],
            "screen_dates": [d.isoformat() for d in T_DATES if split_of(d) == "screen"],
            "confirm_dates": [d.isoformat() for d in T_DATES if split_of(d) == "confirm"],
            "excluded": {k: dict(v) for k, v in sorted(excluded.items())},
            "sha256": fetch.list_hash(questions), "questions": questions}


def resolve(http) -> dict:
    if date.today() < RESOLVE_FROM:
        sys.exit(f"resolve runs on or after {RESOLVE_FROM} (the last vintage exists then)")
    meta = json.loads(ITEMS.read_text())
    fresh, cache, out, transient = dr.PoliteHttp(), {}, [], []
    for q in meta["questions"]:
        try:
            r = round6.observe(q, http, fresh, cache)
        except dr.DataTransient as exc:
            transient.append(f"{q['id']} {dr.redact(str(exc))[:120]}")
            continue
        value = r.get("obs_value")
        if q["question_type"] == "multiple_choice" and value is not None:
            value = round7.mc_index(q["cuts"], value)
        out.append({**q, "outcome": value, "resolution": r})
    if transient:
        sys.exit(f"{len(transient)} transient fetch errors; nothing written, rerun resolve. First: {transient[0]}")
    return {**{k: v for k, v in meta.items() if k != "questions"},
            "items_file_sha256": hashlib.sha256(ITEMS.read_bytes()).hexdigest(),
            "resolved_on": date.today().isoformat(), "questions": out}


# ---------------------------------------------------------------- score


def batch_rows(batch: str) -> dict[str, list[dict]]:
    """Every saved forecast per item, in k order."""
    out: dict[str, list[dict]] = defaultdict(list)
    for line in (score.RUNS / batch / "predictions.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("prediction") is not None:
            out[r["id"]].append(r)
    return {qid: sorted(rs, key=lambda r: int(r["k"])) for qid, rs in out.items()}


def pooled_cdf(rows: list[dict], pool: str = "median") -> list[float]:
    cdfs = [r["cdf_submitted"] for r in rows]
    if len(cdfs) == 1:
        return cdfs[0]
    agg = statistics.median if pool == "median" else statistics.fmean
    return [agg(col) for col in zip(*cdfs)]


def pooled_probs(rows: list[dict], options: list[str], pool: str = "mean") -> list[float]:
    probs = [[r["options"].get(o, 0.0) for o in options] for r in rows]
    agg = statistics.median if pool == "median" else statistics.fmean
    p = [agg(col) for col in zip(*probs)]
    total = sum(p)
    return [x / total for x in p]


def item_score(q: dict, rows: list[dict], pool: str | None = None) -> float:
    if q["question_type"] == "numeric":
        cdf = pooled_cdf(rows, pool or "median")
        return sn.numeric_baseline(cdf, q["outcome"], q["lower_bound"], q["upper_bound"])
    return sn.mc_baseline(pooled_probs(rows, q["options"], pool or "mean"), q["outcome"])


def compare(kind: str, split: str, control: str, arms: list[str], pool: str | None = None,
            outcomes: Path = OUTCOMES) -> dict:
    meta = json.loads(outcomes.read_text())
    qs = {q["id"]: q for q in meta["questions"]
          if q["question_type"] == kind and q["role"] == "primary" and q["outcome"] is not None
          and (split == "all" or q["split"] == split)}
    base = batch_rows(control)
    result = {"kind": kind, "split": split, "control": control, "pool": pool or "live default", "arms": {}}
    for arm in arms:
        rows = batch_rows(arm)
        common = [qid for qid in qs if qid in base and qid in rows]
        diffs = {qid: item_score(qs[qid], rows[qid], pool) - item_score(qs[qid], base[qid], pool) for qid in common}
        groups = {qid: qs[qid]["cluster"] for qid in common}
        mean, lo, hi, p = score.cluster_t(diffs, groups)
        n_clusters = len(set(groups.values()))
        half95 = (hi - lo) / 2
        se = half95 / score.t_quantile(0.975, n_clusters - 1) if half95 else 0.0
        lower80 = mean - score.t_quantile(0.80, n_clusters - 1) * se  # one-sided 80% bound
        result["arms"][arm] = {"items": len(common), "missing": len(qs) - len(common), "clusters": n_clusters,
                               "mean_gain": mean, "ci95": [lo, hi], "p": p, "lower80_one_sided": lower80,
                               "control_mean": statistics.fmean(item_score(qs[q], base[q], pool) for q in common),
                               "arm_mean": statistics.fmean(item_score(qs[q], rows[q], pool) for q in common)}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["build", "resolve", "score"])
    parser.add_argument("--kind", choices=["numeric", "multiple_choice"])
    parser.add_argument("--split", choices=["screen", "confirm", "all"], default="screen")
    parser.add_argument("--control")
    parser.add_argument("--arms", help="comma-separated batch names")
    parser.add_argument("--pool", choices=["median", "mean"], default=None)
    args = parser.parse_args()
    if args.step == "score":
        if not (args.kind and args.control and args.arms):
            parser.error("score needs --kind, --control and --arms")
        result = compare(args.kind, args.split, args.control, args.arms.split(","), args.pool)
        round5.OUT.mkdir(exist_ok=True)
        path = round5.OUT / f"round9-{args.kind}-{args.split}-{args.control}{'-' + args.pool if args.pool else ''}.json"
        path.write_text(json.dumps(result, indent=1, default=str))
        print(json.dumps(result, indent=1, default=str))
        return
    import dotenv

    dotenv.load_dotenv()  # FRED_API_KEY for the fetchers; never printed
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
    print(json.dumps(Counter((q["question_type"], q["role"], q["split"]) for q in qs).most_common()))


if __name__ == "__main__":
    main()
