"""
Dry-run comparison on Metaculus's bot-benchmarking questions (benchmarks/PLAN-benchmark-32979.md v2).

    uv run python -m backtest.benchmark_32979 freeze                       # pick the 40 questions, no requests
    uv run --env-file .env python -m backtest.benchmark_32979 snapshot NAME  # CP snapshot with the CKAI token
    uv run python -m backtest.benchmark_32979 compare RESULTS SNAPSHOT     # rank gaps from the crowd, no requests

`freeze` reads the saved listing (backtest/data/benchmark-32979/page-*.json, from backtest.benchmark_probe) and
writes ids-v2.json; its SHA-256 is pinned in ckai_bot.py (BENCHMARK_IDS_SHA256). `snapshot` reads each picked
post once with METACULUS_BENCHMARK_TOKEN (the account granted project 32979; never printed or saved) and stores
the latest community prediction per question. Nothing is posted.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

PROJECT = 32979
SERIES = "bot-benchmarking-question-list"
DATA = Path(__file__).parent / "data" / f"benchmark-{PROJECT}"
IDS = DATA / "ids-v2.json"
N_TOTAL = 40
PER_POST = 2
WAIT = 4.0
# Series a post must not be in: live competitions the bot enters or may enter.
EXCLUDED_SERIES_WORDS = ("minibench", "futureeval", "aib", "cup")
REVIEW_QUOTA = {"binary": 4, "numeric": 3, "discrete": 3, "date": 1, "multiple_choice": 2}


def excluded_series(slug: str) -> bool:
    s = slug.lower()
    return any(w in s for w in EXCLUDED_SERIES_WORDS)


def post_ok(post: dict) -> bool:
    projects = post.get("projects") or {}
    if projects.get("tournament"):
        return False
    slugs = [str(s.get("slug") or "") for s in projects.get("question_series") or []]
    return SERIES in slugs and not any(excluded_series(s) for s in slugs)


def questions_of(post: dict) -> list[dict]:
    if post.get("question"):
        return [post["question"]]
    return list((post.get("group_of_questions") or {}).get("questions") or [])


def cp_binary(q: dict) -> float | None:
    latest = ((q.get("aggregations") or {}).get("recency_weighted") or {}).get("latest") or {}
    fv = latest.get("forecast_values")
    if isinstance(fv, list) and len(fv) == 2:
        return float(fv[1])
    centers = latest.get("centers")
    return float(centers[0]) if centers else None


def band(p: float) -> int:
    """0: at or below 3% (or at or above 97%), 1: 3-30% (70-97%), 2: 30-70%."""
    m = min(p, 1 - p)
    return 0 if m <= 0.03 + 1e-9 else 1 if m <= 0.30 + 1e-9 else 2


def rank_key(qid: int) -> str:
    return hashlib.sha256(f"bench32979:{qid}".encode()).hexdigest()


def load_listing() -> list[dict]:
    pages = sorted(DATA.glob("page-*.json"))
    if not pages:
        sys.exit("no saved listing; run: uv run --env-file .env python -m backtest.benchmark_probe")
    return [p for f in pages for p in json.loads(f.read_text())["results"]]


def pick(posts: list[dict]) -> list[dict]:
    """All open non-binary questions in the pool, then binary ones by hash, spread across CP bands, at most
    PER_POST per post overall."""
    pool = []
    for post in posts:
        if post.get("conditional") or not post_ok(post):
            continue
        for q in questions_of(post):
            if q.get("status") == "open":
                pool.append((post, q))
    per_post: dict[int, int] = {}
    picked: list[dict] = []

    def take(post: dict, q: dict, why: str) -> None:
        per_post[post["id"]] = per_post.get(post["id"], 0) + 1
        picked.append({"post_id": post["id"], "question_id": q["id"], "type": q["type"], "why": why,
                       "title": q.get("title") or post.get("title")})

    for post, q in sorted((x for x in pool if x[1]["type"] != "binary"), key=lambda x: rank_key(x[1]["id"])):
        if per_post.get(post["id"], 0) < PER_POST:
            take(post, q, "every non-binary type")
    bands: dict[int, list] = {0: [], 1: [], 2: []}
    for post, q in pool:
        p = cp_binary(q) if q["type"] == "binary" else None
        if p is not None:
            bands[band(p)].append((post, q))
    for b in bands.values():
        b.sort(key=lambda x: rank_key(x[1]["id"]))
    while len(picked) < N_TOTAL and any(bands.values()):
        for b_id in (0, 1, 2):
            while bands[b_id] and len(picked) < N_TOTAL:
                post, q = bands[b_id].pop(0)
                if per_post.get(post["id"], 0) < PER_POST:
                    take(post, q, f"binary band {b_id}")
                    break
    return picked


def freeze() -> None:
    if IDS.exists():
        sys.exit(f"{IDS} exists; it is frozen and never overwritten")
    picked = pick(load_listing())
    IDS.write_text(json.dumps({"project": PROJECT, "made_utc": datetime.now(timezone.utc).isoformat(),
                               "questions": picked}, indent=1) + "\n")
    from collections import Counter
    print(f"picked {len(picked)}: {dict(Counter(x['type'] for x in picked))}; "
          f"{dict(Counter(x['why'] for x in picked))}; posts {len({x['post_id'] for x in picked})}")
    print("sha256", hashlib.sha256(IDS.read_bytes()).hexdigest())


def snapshot(name: str) -> None:
    token = os.environ.get("METACULUS_BENCHMARK_TOKEN", "")
    if not token:
        sys.exit("METACULUS_BENCHMARK_TOKEN isn't set (the CKAI account's token, in .env)")
    out = DATA / f"snapshot-{name}.json"
    if out.exists():
        sys.exit(f"{out} exists; snapshots are never overwritten")
    ids = json.loads(IDS.read_text())["questions"]
    want = {x["question_id"] for x in ids}
    rows: dict[int, dict] = {}
    for i, post_id in enumerate(sorted({x["post_id"] for x in ids})):
        if i:
            time.sleep(WAIT)
        problem, payload = None, None
        try:
            r = requests.get(f"https://www.metaculus.com/api/posts/{post_id}/", params={"with_cp": "true"},
                             headers={"Authorization": f"Token {token}"}, timeout=60)
            if r.status_code != 200:
                problem = f"HTTP {r.status_code}"
            else:
                payload = r.json()
        except (requests.RequestException, ValueError) as exc:
            problem = type(exc).__name__  # the class name only: exception text can carry the URL
        when = datetime.now(timezone.utc).isoformat()
        if problem:
            partial = out.with_name(out.stem + "-partial.json")
            if partial.exists():
                sys.exit(f"post {post_id}: {problem}; {partial.name} exists and is never overwritten")
            partial.write_text(json.dumps({"questions": {str(k): v for k, v in rows.items()}}, indent=1) + "\n")
            sys.exit(f"post {post_id}: {problem}; {len(rows)} questions saved to {partial.name}")
        for q in questions_of(payload):
            if q["id"] in want:
                rw = (q.get("aggregations") or {}).get("recency_weighted") or {}
                rows[q["id"]] = {"fetched_utc": when, "status": q.get("status"), "type": q.get("type"),
                                 "scaling": q.get("scaling"), "options": q.get("options"),
                                 "latest": rw.get("latest")}
    missing = want - set(rows)
    out.write_text(json.dumps({"questions": {str(k): v for k, v in rows.items()}}, indent=1) + "\n")
    print(f"snapshot {out.name}: {len(rows)} of {len(want)} questions" + (f"; missing {sorted(missing)}" if missing else ""))


# ---- compare (no requests) ------------------------------------------------------------------------------------

CLAMP = (0.01, 0.99)  # main.py clamps binary forecasts to 1-99%; the CP is clipped the same way for ranking


def logit(p: float) -> float:
    p = min(max(p, CLAMP[0]), CLAMP[1])
    return math.log(p / (1 - p))


def cdf_quantile(cdf: list[float], level: float) -> float:
    """Position in [0, 1] (Metaculus's internal location) where a 201-point CDF reaches `level`."""
    n = len(cdf) - 1
    for i in range(1, len(cdf)):
        if cdf[i] >= level:
            lo, hi = cdf[i - 1], cdf[i]
            frac = 0.0 if hi == lo else (level - lo) / (hi - lo)
            return (i - 1 + frac) / n
    return 1.0


def gap(kind: str, bot: dict, cp: dict) -> float | None:
    """Distance of the bot's forecast from the CP. binary: |logit difference|, both clipped to the bot's 1-99%
    clamp (the clamp itself is reported separately); numeric, discrete and date: the mean absolute difference of
    the two 201-point CDFs on Metaculus's internal grid (the 1-Wasserstein distance in [0, 1] location units, which
    handles log scales and medians censored at an open bound); multiple choice: total variation distance, options
    matched by name."""
    latest = cp.get("latest") or {}
    fv = latest.get("forecast_values")
    if kind == "binary":
        if bot.get("p") is None or not fv or len(fv) != 2 or fv[1] is None:
            return None
        return abs(logit(bot["p"]) - logit(fv[1]))
    if kind in ("numeric", "discrete", "date"):
        cdf = bot.get("cdf")
        if not cdf or not fv or len(cdf) != len(fv):
            return None
        return sum(abs(a - c) for a, c in zip(cdf, fv)) / len(fv)
    if kind == "multiple_choice":
        probs, options = bot.get("probs"), cp.get("options")
        if not probs or not fv or not options or len(options) != len(fv) or set(probs) != set(options):
            return None  # unmatched option names are listed under no_gap, never counted as 0
        if any(c is None for c in fv):
            return None
        return 0.5 * sum(abs(probs[o] - c) for o, c in zip(options, fv))
    return None


def compare(results_path: str, snapshot_path: str) -> None:
    dest = Path(results_path).with_name(f"compare-{Path(snapshot_path).stem}.json")
    if dest.exists():
        sys.exit(f"{dest} exists; outputs are never overwritten")
    rows = [json.loads(line) for line in Path(results_path).read_text().splitlines() if line.strip()]
    snap = json.loads(Path(snapshot_path).read_text())["questions"]
    scored = []
    for r in rows:
        cp = snap.get(str(r.get("question_id")))
        kind = (cp or {}).get("type")
        g = gap(kind, r.get("forecast") or {}, cp) if cp and not r.get("lost") else None
        scored.append({"question_id": r.get("question_id"), "url": r.get("url"), "type": kind, "gap": g,
                       "lost": r.get("lost", False)})
    out = {"lost": [s for s in scored if s["lost"]], "no_gap": [s for s in scored if not s["lost"] and s["gap"] is None]}
    # The clamp, reported apart from the ranking: binary questions whose CP lies outside the bot's 1-99% range.
    out["cp_outside_clamp"] = [
        {"question_id": int(k), "cp": v["latest"]["forecast_values"][1]}
        for k, v in snap.items()
        if v.get("type") == "binary" and len((v.get("latest") or {}).get("forecast_values") or []) == 2
        and v["latest"]["forecast_values"][1] is not None
        and not CLAMP[0] <= v["latest"]["forecast_values"][1] <= CLAMP[1]
    ]
    review = []
    for kind, k in REVIEW_QUOTA.items():
        top = sorted((s for s in scored if s["type"] == kind and s["gap"] is not None), key=lambda s: -s["gap"])
        review += top[:k]
    out["review"] = review
    out["not_run"] = sorted(int(k) for k in snap if int(k) not in {r.get("question_id") for r in rows})
    out["forecast_error"] = [r.get("question_id") for r in rows if r.get("forecast_error")]
    out["all"] = scored
    dest.write_text(json.dumps(out, indent=1) + "\n")
    print(f"not run {len(out['not_run'])}, lost {len(out['lost'])}, no gap {len(out['no_gap'])}, review {len(review)}, "
          f"binary CP outside the clamp {len(out['cp_outside_clamp'])} -> {dest}")


def main() -> None:
    cmd = sys.argv[1:2]
    if cmd == ["freeze"]:
        freeze()
    elif cmd == ["snapshot"] and len(sys.argv) == 3:
        snapshot(sys.argv[2])
    elif cmd == ["compare"] and len(sys.argv) == 4:
        # Results and comparisons hold CP values from the granted account: keep them in gitignored folders.
        import subprocess

        output = Path(sys.argv[2]).with_name(f"compare-{Path(sys.argv[3]).stem}.json")
        for f in (*sys.argv[2:4], str(output)):
            if subprocess.run(["git", "check-ignore", "-q", f]).returncode != 0:
                sys.exit(f"{f} isn't in a gitignored folder (use backtest/data/ or backtest/runs/)")
        compare(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
