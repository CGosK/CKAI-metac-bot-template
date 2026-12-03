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


def r9_id(r7_id: str, kind: str, prefix: str = "r9") -> str:
    return hashlib.sha256(f"{prefix}|{kind}|{r7_id}".encode()).hexdigest()[:16]


def walk(candidates: list[dict], per: int = PER_T_H, backups: int = BACKUPS) -> tuple[list[dict], list[dict]]:
    """round7.walk with round 9's counts: `per` primaries at k = 3, then `backups` backups; one series per
    question, family cap."""
    prim, back, used, fam = [], [], set(), Counter()
    for c in candidates:
        if not c["ok"] or c["key"] in used or fam[c["family"]] >= round6.FAMILY_CAP:
            continue
        if len(prim) < per:
            prim.append(c)
        elif len(back) < backups:
            back.append(c)
        else:
            break
        used.add(c["key"])
        fam[c["family"]] += 1
    return prim, back


def build(http, t_dates=None, horizons_for=None, per: int = PER_T_H, backups: int = BACKUPS, salt: str = "round9",
          id_prefix: str = "r9", split_fn=None, mc_twins: bool = True, round_no: int = 9,
          plan: str = "PLAN-technique-screen.md") -> dict:
    """The defaults build R9N/R9M exactly as before; round9b.py passes its own dates and counts."""
    t_dates = T_DATES if t_dates is None else t_dates
    horizons_for = horizons_for or (lambda t: round6.HORIZONS)
    split_fn = split_fn or split_of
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

    for t_date in t_dates:
        for h in horizons_for(t_date):
            cands = sorted(((s, sid, k) for s, sid in keys for k in KS),
                           key=lambda c: hashlib.sha256(f"{salt}:{t_date}{h}{c[0]}:{c[1]}{c[2]}".encode()).hexdigest())
            seen = []
            for source, sid, k in cands:
                c = candidate(source, sid, t_date, h, k)
                if c:
                    seen.append(c)
                prim, back = walk(seen, per, backups)
                if len(prim) == per and len(back) == backups:
                    break
            prim, back = walk(seen, per, backups)
            if len(prim) != per or len(back) != backups:
                raise SystemExit(f"build check failed: T {t_date} h {h} has {len(prim)} numeric and {len(back)} "
                                 "backups; nothing written")
            bg = backgrounds.get
            for role, chosen in (("primary", prim), ("backup", back)):
                for rank, c in enumerate(chosen):
                    q = round7.numeric_question(c, t_date, h, role, rank, bg(c["key"], ""))
                    questions.append({**q, "id": r9_id(q["id"], "numeric", id_prefix), "split": split_fn(t_date)})
                    if role == "primary" and mc_twins:
                        m = round7.mc_question(c, t_date, h, bg(c["key"], ""))
                        questions.append({**m, "id": r9_id(m["id"], "mc", id_prefix), "role": "primary", "rank": rank,
                                          "split": split_fn(t_date)})
            print(f"T {t_date} ({split_fn(t_date)}) h {h}: {len(prim)} numeric{' + MC twins' if mc_twins else ''}, {len(back)} backup "
                  f"(requests {http.requests}, cache hits {http.cache_hits})", flush=True)
    return {"round": round_no, "plan": plan, "self_made": True,
            "dataset_commit": meta["dataset_commit"], "freeze_from": "2026-08-01",
            "source_items_sha256": meta["sha256"],
            "data_research_sha256": hashlib.sha256(Path(dr.__file__).read_bytes()).hexdigest(),
            "t_dates": [d.isoformat() for d in t_dates],
            "screen_dates": [d.isoformat() for d in t_dates if split_fn(d) == "screen"],
            "confirm_dates": [d.isoformat() for d in t_dates if split_fn(d) == "confirm"],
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


FAIL_SHARE = 0.05  # plan: an arm with more than 5% parse failures is reported, not scored


def first_launch(batch: str) -> dict[str, str]:
    """The first launch block of a batch's launch.txt (resumes append more)."""
    text = (score.RUNS / batch / "launch.txt").read_text()
    lines: dict[str, str] = {}
    for line in text.splitlines():
        if ": " not in line:
            continue
        key, value = line.split(": ", 1)
        if key == "command" and "command" in lines:
            break
        lines.setdefault(key, value)
    return lines


def launch_problems(control: str, arm: str) -> list[str]:
    """Why the two batches can't be compared: a control not run as the template, or different items or
    data-block settings."""
    c, a = first_launch(control), first_launch(arm)
    out = []
    if c.get("prompt_arm") != "template":
        out.append(f"control {control} ran prompt_arm {c.get('prompt_arm')!r}, not template")
    for key in ("questions_sha256", "data_block", "forecaster", "effort", "predictions_per_question", "plan_sha256"):
        if c.get(key) != a.get(key):
            out.append(f"{key} differs: {c.get(key)!r} vs {a.get(key)!r}")
    for name, lines in (("control", c), ("arm", a)):  # batches from before these lines ran with the template
        if lines.get("numeric_percentiles", "6") != "6" or lines.get("numeric_tail_floor", "0") not in ("0", "0.0"):
            out.append(f"{name} ran with live numeric settings (NUMERIC_PERCENTILES {lines.get('numeric_percentiles')}, "
                       f"NUMERIC_TAIL_FLOOR {lines.get('numeric_tail_floor')}); arms must set the prompt")
    return out


def cluster_means(values: dict[str, float], groups: dict[str, str]) -> float:
    by: dict[str, list[float]] = defaultdict(list)
    for qid, v in values.items():
        by[groups[qid]].append(v)
    return statistics.fmean(statistics.fmean(v) for v in by.values())


def mc_brier(q: dict, rows: list[dict], pool: str | None = None) -> float:
    probs = pooled_probs(rows, q["options"], pool or "mean")
    return sum((p - (1.0 if i == q["outcome"] else 0.0)) ** 2 for i, p in enumerate(probs))


def paired(diffs: dict[str, float], groups: dict[str, str]) -> dict:
    mean, lo, hi, p = score.cluster_t(diffs, groups)
    n_clusters = len(set(groups.values()))
    half95 = (hi - lo) / 2
    se = half95 / score.t_quantile(0.975, n_clusters - 1) if half95 else 0.0
    return {"mean_gain": mean, "ci95": [lo, hi], "p": p,
            "lower80_one_sided": mean - score.t_quantile(0.80, n_clusters - 1) * se}


def compare(kind: str, split: str, control: str, arms: list[str], pool: str | None = None,
            outcomes: Path = OUTCOMES) -> dict:
    """Each arm paired with the control on the split's resolved primary items. Gains are arm minus control in
    Metaculus baseline points (higher is better); for multiple choice also control minus arm Brier."""
    meta = json.loads(outcomes.read_text())
    qs = {q["id"]: q for q in meta["questions"]
          if q["question_type"] == kind and q["role"] == "primary" and q["outcome"] is not None
          and (split == "all" or q["split"] == split)}
    unresolved = sum(1 for q in meta["questions"] if q["question_type"] == kind and q["role"] == "primary"
                     and q["outcome"] is None and (split == "all" or q["split"] == split))
    base = batch_rows(control)
    control_missing = sorted(qid for qid in qs if qid not in base)
    result = {"kind": kind, "split": split, "control": control, "pool": pool or "live default",
              "items": len(qs), "unresolved_items": unresolved,
              "control_missing": control_missing,
              "control_failure_share": len(control_missing) / len(qs) if qs else None, "arms": {}}
    for arm in arms:
        rows = batch_rows(arm)
        arm_missing = sorted(qid for qid in qs if qid not in rows)
        entry: dict = {"arm_missing": arm_missing, "failure_share": len(arm_missing) / len(qs) if qs else None}
        problems = launch_problems(control, arm)
        if problems:
            entry.update(scored=False, why="; ".join(problems))
            result["arms"][arm] = entry
            continue
        if entry["failure_share"] is not None and entry["failure_share"] > FAIL_SHARE:
            entry.update(scored=False, why=f"parse failures {entry['failure_share']:.1%} > {FAIL_SHARE:.0%}")
            result["arms"][arm] = entry
            continue
        common = [qid for qid in qs if qid in base and qid in rows]
        groups = {qid: qs[qid]["cluster"] for qid in common}
        if len(set(groups.values())) < 2:
            entry.update(scored=False, why="fewer than 2 date clusters with both forecasts")
            result["arms"][arm] = entry
            continue
        ctl = {qid: item_score(qs[qid], base[qid], pool) for qid in common}
        ours = {qid: item_score(qs[qid], rows[qid], pool) for qid in common}
        entry.update(scored=True, items=len(common), clusters=len(set(groups.values())),
                     control_mean=cluster_means(ctl, groups), arm_mean=cluster_means(ours, groups),
                     **paired({qid: ours[qid] - ctl[qid] for qid in common}, groups))
        if kind == "multiple_choice":
            entry["brier"] = paired({qid: mc_brier(qs[qid], base[qid], pool) - mc_brier(qs[qid], rows[qid], pool)
                                     for qid in common}, groups)
        result["arms"][arm] = entry
    return result


BINARY_SPLIT = DATA / "round9-binary-split.json"


def binary_split(questions: list[dict]) -> dict:
    """Whole clusters (score.clusters) to screen or confirm, balanced within each source: clusters in hash
    order, each to the half with fewer of that source's questions so far."""
    groups = score.clusters(questions)
    members: dict[str, list[dict]] = defaultdict(list)
    for q in questions:
        members[groups[q["id"]]].append(q)
    makeup = {c: Counter(q["source"] for q in qs) for c, qs in members.items()}
    counts = {half: Counter() for half in ("screen", "confirm")}
    half_of: dict[str, str] = {}

    def imbalance(screen: Counter, confirm: Counter) -> int:
        return sum(abs(screen[s] - confirm[s]) for s in set(screen) | set(confirm))

    # Largest clusters first (ties in hash order); each goes to the half that leaves the per-source counts
    # most even, by its real source makeup.
    order = sorted(members, key=lambda c: (-len(members[c]),
                                           hashlib.sha256(f"round9-binary|{c}".encode()).hexdigest()))
    for c in order:
        to_screen = imbalance(counts["screen"] + makeup[c], counts["confirm"])
        to_confirm = imbalance(counts["screen"], counts["confirm"] + makeup[c])
        half = "screen" if to_screen <= to_confirm else "confirm"
        half_of[c] = half
        counts[half] += makeup[c]
    ids = {half: sorted(q["id"] for c, qs in members.items() if half_of[c] == half for q in qs)
           for half in ("screen", "confirm")}
    return {"rule": "whole clusters (score.clusters), largest first, each to the half that keeps per-source "
                    "counts most even", "clusters": len(members),
            "counts": {h: dict(c) for h, c in counts.items()}, **ids,
            "sha256": hashlib.sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest()}


def binary_rows(batch: str, k_max: int | None = None) -> dict[str, list[float]]:
    out: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for line in (score.RUNS / batch / "predictions.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("prediction") is not None and (k_max is None or int(r["k"]) < k_max):
            out[r["id"]].append((int(r["k"]), float(r["prediction"])))
    return {qid: [p for _, p in sorted(v)] for qid, v in out.items()}


def compare_binary(control: str, arm: str, half: str, k_control: int, k_arm: int,
                   split_file: Path = BINARY_SPLIT) -> dict:
    """The arm (median of its first k_arm draws, as the live bot pools) paired with the control (median of its
    first k_control draws) on one half of the split; log-score and Brier gains (arm better is positive), cluster
    t-test over score.clusters."""
    meta = json.loads(score.QUESTIONS.read_text())
    questions = meta["questions"] if isinstance(meta, dict) else meta
    wanted = set(json.loads(split_file.read_text())[half])
    qs = {q["id"]: q for q in questions if q["id"] in wanted}
    groups_all = score.clusters(questions)
    c_rows, a_rows = binary_rows(control, k_control), binary_rows(arm, k_arm)
    c_missing = sorted(qid for qid in qs if len(c_rows.get(qid, [])) < k_control)
    a_missing = sorted(qid for qid in qs if len(a_rows.get(qid, [])) < k_arm)
    result = {"control": control, "arm": arm, "half": half, "k_control": k_control, "k_arm": k_arm,
              "items": len(qs), "control_missing": c_missing, "arm_missing": a_missing,
              "arm_failure_share": len(a_missing) / len(qs) if qs else None}
    c_launch, a_launch = first_launch(control), first_launch(arm)
    problems = [f"{key} differs: {c_launch.get(key)!r} vs {a_launch.get(key)!r}"
                for key in ("questions_sha256", "forecaster") if c_launch.get(key) != a_launch.get(key)]

    def effort(lines: dict) -> str:  # batches from before round 3 have no effort line: they ran at high
        return lines.get("effort", "high").split(" ")[0]

    if effort(c_launch) != effort(a_launch):
        problems.append(f"effort differs: {effort(c_launch)} vs {effort(a_launch)}")
    if c_launch.get("research") == "wikipedia" and not (
        a_launch.get("research") == "joined" and f"--sources {control}" in a_launch.get("command", "")
    ):
        problems.append(f"the arm doesn't reuse {control}'s stored research (--research joined --sources {control})")
    if problems:
        return {**result, "scored": False, "why": "; ".join(problems)}
    if result["arm_failure_share"] and result["arm_failure_share"] > FAIL_SHARE:
        return {**result, "scored": False, "why": f"parse failures {result['arm_failure_share']:.1%} > {FAIL_SHARE:.0%}"}
    common = [qid for qid in qs if qid not in c_missing and qid not in a_missing]
    groups = {qid: groups_all[qid] for qid in common}
    if len(set(groups.values())) < 2:
        return {**result, "scored": False, "why": "fewer than 2 clusters with both forecasts"}
    pc = {qid: statistics.median(c_rows[qid][:k_control]) for qid in common}
    pa = {qid: statistics.median(a_rows[qid][:k_arm]) for qid in common}
    y = {qid: int(float(qs[qid]["outcome"])) for qid in common}
    # score.log_score is a loss (-log p): the gain is the control's loss minus the arm's
    log_gain = {qid: score.log_score(pc[qid], y[qid]) - score.log_score(pa[qid], y[qid]) for qid in common}
    brier_gain = {qid: score.brier(pc[qid], y[qid]) - score.brier(pa[qid], y[qid]) for qid in common}
    return {**result, "scored": True, "used": len(common), "clusters": len(set(groups.values())),
            "log": paired(log_gain, groups), "brier": paired(brier_gain, groups),
            "brier_control": statistics.fmean(score.brier(pc[q], y[q]) for q in common),
            "brier_arm": statistics.fmean(score.brier(pa[q], y[q]) for q in common)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["build", "resolve", "score", "binary-split", "score-binary"])
    parser.add_argument("--kind", choices=["numeric", "multiple_choice"])
    parser.add_argument("--split", choices=["screen", "confirm", "all"], default="screen")
    parser.add_argument("--control")
    parser.add_argument("--arms", help="comma-separated batch names")
    parser.add_argument("--pool", choices=["median", "mean"], default=None)
    parser.add_argument("--half", choices=["screen", "confirm"], default="screen")
    parser.add_argument("--k-arm", type=int, default=1, help="score-binary: the arm's draws pooled (median)")
    parser.add_argument("--k-control", type=int, default=None, help="score-binary: default the same as --k-arm")
    parser.add_argument("--allow-unequal-k", action="store_true",
                        help="score-binary: allow different k (the gain then includes pooling)")
    args = parser.parse_args()
    if args.step == "binary-split":
        if BINARY_SPLIT.exists():
            sys.exit(f"{BINARY_SPLIT} exists; it is never overwritten.")
        meta = json.loads(score.QUESTIONS.read_text())
        result = binary_split(meta["questions"] if isinstance(meta, dict) else meta)
        BINARY_SPLIT.write_text(json.dumps(result, indent=1))
        print(json.dumps({k: result[k] for k in ("clusters", "counts", "sha256")}, indent=1))
        return
    if args.step == "score-binary":
        if not (args.control and args.arms):
            parser.error("score-binary needs --control and --arms")
        if args.k_control is None:
            args.k_control = args.k_arm
        if args.k_control != args.k_arm and not args.allow_unequal_k:
            parser.error("--k-control and --k-arm differ: the gain would include pooling; add --allow-unequal-k")
        round5.OUT.mkdir(exist_ok=True)
        for arm in args.arms.split(","):
            result = compare_binary(args.control, arm, args.half, args.k_control, args.k_arm)
            path = round5.OUT / f"round9-binary-{args.half}-{args.control}-vs-{arm}.json"
            path.write_text(json.dumps(result, indent=1, default=str))
            print(json.dumps({k: v for k, v in result.items() if not k.endswith("_missing")}, indent=1, default=str))
        return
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
