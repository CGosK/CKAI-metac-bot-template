"""
Round 12 (benchmarks/PLAN-round12-similar-questions.md v2, local): similar resolved questions as research.

    uv run python -m backtest.round12 pool        # S0: pool, known dates, matches for the 325 (no model calls)
    uv run python -m backtest.round12 gapcheck    # S0: known dates vs deadlines on Metaculus/Manifold test items
    uv run python -m backtest.round12 pairs       # S0: relevance-labelling pairs at 5 cut-offs (no outcomes)
    uv run python -m backtest.round12 threshold   # S0: threshold from both labellers' files
    uv run python -m backtest.round12 f1          # F1: free predictive check (stop rule only)

Pool: single-market questions (Manifold, Metaculus, Polymarket) in ForecastBench's question sets at the pinned
commit (backtest/data/forecastbench-86b92ba/, downloaded as fetch.py does), resolved to 0 or 1 in a resolution
set, one entry per (source, id): text and close date from its earliest set, outcome and resolution date from the
latest set that has it resolved. Known date = the latest of the resolution date, the scheduled close and the
latest date stated in the question text. A pool item is eligible for a test question frozen at T when its known
date is at least GAP days before T (7, or 14 for Metaculus and Manifold), its scheduled close is on or before T,
and it is not the test question, its group, or a copy of it on another platform.

Retrieval: TF-IDF (unigrams and bigrams, stop words dropped, numbers and dates replaced by placeholders) on the
question plus its own criteria text, idf over the pool; cosine; at most one match per pool group, ties broken by
the more recent known date; up to 5 matches at or above the threshold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

from backtest import fetch, families, score

DATA = fetch.DATA_DIR
SETS = DATA / "forecastbench-86b92ba"
QUESTIONS = DATA / "questions.json"
OUT = score.OUT
MARKETS = fetch.MARKETS
GAP = {"polymarket": 7, "metaculus": 14, "manifold": 14}
MAX_MATCHES = 5
CUTOFFS = (0.20, 0.30, 0.40, 0.50, 0.60)
PLAN = "PLAN-round12-similar-questions.md"
SNAPSHOT = "2026-11-22"  # the pinned commit's date (GitHub API): resolutions are as of then

MONTHS = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                           "september", "october", "november", "december"])}
MONTHS.update({m[:3]: v for m, v in list(MONTHS.items())})
STOP = set("""a an the of to in on for by at is be will would was were are or and as with from that this these those
it its than then there their what which who whom when where how before after during between under over above below
any all each per vs via into out up down not no yes if""".split())
_TAG = re.compile(r"\[(polymarket|metaculus|manifold|kalshi)\]", re.I)


def _d(text: str | None) -> date | None:
    if not text or text in fetch.MISSING:
        return None
    try:
        return date.fromisoformat(str(text)[:10])
    except ValueError:
        return None


def text_deadline(text: str, default_year: int) -> date | None:
    """The latest date stated in a question: "September 1, 2026", "Sep 1", "end of 2026", "in 2026"."""
    t = text.lower()
    found: list[date] = []
    for m in re.finditer(r"\b(january|february|march|april|may|june|july|august|september|october|november|"
                         r"december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?\s+(\d{1,2})(?:st|nd|rd|th)?"
                         r"(?:,?\s+(\d{4}))?", t):
        mon = MONTHS.get(m.group(1)[:3])
        year = int(m.group(3)) if m.group(3) else default_year
        try:
            found.append(date(year, mon, int(m.group(2))))
        except ValueError:
            pass
    for m in re.finditer(r"\b(?:in|by|before|end of|during|through|throughout)\s+(20\d\d)\b", t):
        found.append(date(int(m.group(1)), 12, 31))
    for m in re.finditer(r"\b(january|february|march|april|may|june|july|august|september|october|november|"
                         r"december)\s+(20\d\d)\b", t):
        mon = MONTHS[m.group(1)]
        nxt = date(int(m.group(2)) + (mon == 12), mon % 12 + 1, 1)
        found.append(nxt - timedelta(days=1))
    for m in re.finditer(r"\b(?:end of|before|by|in|during|through)\s+(january|february|march|april|may|june|july|"
                         r"august|september|october|november|december)\b(?!\s+\d)", t):
        mon = MONTHS[m.group(1)]  # a month with no day or year: its last day, in the default year
        nxt = date(default_year + (mon == 12), mon % 12 + 1, 1)
        found.append(nxt - timedelta(days=1))
    return max(found) if found else None


def _criteria(q: dict) -> str:
    for key in ("market_info_resolution_criteria", "resolution_criteria"):
        v = q.get(key)
        if fetch._present(v) and not str(v).startswith(fetch.TEMPLATE_CRITERIA):
            return fetch.URL.sub("", str(v))
    return ""


def load_pool(sets_dir: Path = SETS) -> dict[tuple[str, str], dict]:
    pool: dict[tuple[str, str], dict] = {}
    for qf in sorted(sets_dir.glob("*-llm.json")):
        set_date = qf.name[:10]
        rf = sets_dir / f"{set_date}_resolution_set.json"
        if not rf.exists():
            continue
        questions = json.loads(qf.read_text())["questions"]
        res = {(r["source"], r["id"]): r for r in json.loads(rf.read_text())["resolutions"]
               if isinstance(r["id"], str) and r["source"] in MARKETS}
        for q in questions:
            if q["source"] not in MARKETS or not isinstance(q["id"], str):
                continue
            key = (q["source"], q["id"])
            r = res.get(key)
            if key not in pool:
                pool[key] = {"source": q["source"], "id": q["id"], "question": q["question"].strip(),
                             "criteria": _criteria(q), "group": fetch.group_for(q),
                             "freeze": q["freeze_datetime"][:10], "close": str(q.get("market_info_close_datetime"))[:10],
                             "outcome": None, "resolution_date": None, "resolved_in_set": None}
            if r is not None and r.get("resolved") in (True, "True"):
                try:
                    v = float(r["resolved_to"])
                except (TypeError, ValueError):
                    continue
                if v in (0.0, 1.0):  # the latest set that has it resolved wins
                    pool[key].update(outcome=int(v), resolution_date=str(r["resolution_date"])[:10],
                                     resolved_in_set=set_date)
    out = {}
    for key, p in pool.items():
        if p["outcome"] is None:
            continue
        res_d, close_d = _d(p["resolution_date"]), _d(p["close"])
        year = (close_d or res_d or date(2026, 1, 1)).year
        dl = text_deadline(p["question"], year)
        known = max(d for d in (res_d, close_d, dl) if d is not None)
        out[key] = {**p, "text_deadline": dl.isoformat() if dl else None, "known_date": known.isoformat()}
    return out


# ---------------------------------------------------------------- retrieval


def tokens(text: str) -> list[str]:
    t = _TAG.sub(" ", text.lower())
    t = re.sub(r"\b(january|february|march|april|may|june|july|august|september|october|november|december|"
               r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\b", " DATE ", t)
    t = re.sub(r"[$€£]?\d[\d,.]*(%|k|m|b|bn|st|nd|rd|th)?", " NUM ", t)
    words = [w for w in re.findall(r"[a-z]+|DATE|NUM", t) if w not in STOP]
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


class Index:
    def __init__(self, docs: dict[tuple[str, str], str]):
        self.tf = {k: Counter(tokens(v)) for k, v in docs.items()}
        df = Counter(t for c in self.tf.values() for t in c)
        n = len(docs)
        self.idf = {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}
        self.vec = {k: self._norm(c) for k, c in self.tf.items()}

    def _norm(self, c: Counter) -> dict[str, float]:
        v = {t: (1 + math.log(f)) * self.idf.get(t, 0.0) for t, f in c.items()}
        s = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / s for t, x in v.items()}

    def query(self, text: str) -> dict[str, float]:
        return self._norm(Counter(tokens(text)))

    @staticmethod
    def cos(a: dict[str, float], b: dict[str, float]) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(x * b.get(t, 0.0) for t, x in a.items())


def _norm_title(s: str) -> str:
    return re.sub(r"\W+", " ", _TAG.sub(" ", s.lower())).strip()


def eligible(p: dict, test: dict, t: date) -> bool:
    if (p["source"], p["id"]) == (test["source"], test["id"]) or p["group"] == test["group"]:
        return False
    if _norm_title(p["question"]) == _norm_title(test["question"]):
        return False  # the same market on another platform
    close = _d(p["close"])
    if close is None or close > t:
        return False
    return date.fromisoformat(p["known_date"]) <= t - timedelta(days=GAP[p["source"]])


def candidates(test: dict, pool: dict, index: Index, floor: float = min(CUTOFFS)) -> list[dict]:
    """Eligible pool items at or above `floor`, best first, at most one per group."""
    t = date.fromisoformat(test["freeze_datetime"][:10])
    q = index.query(test["question"] + " " + test.get("criteria_text", ""))
    scored = []
    for key, p in pool.items():
        if not eligible(p, test, t):
            continue
        c = Index.cos(q, index.vec[key])
        if c >= floor:
            scored.append((c, p["known_date"], key))
    scored.sort(key=lambda x: (-x[0], [-ord(ch) for ch in x[1]]))
    seen, out = set(), []
    for c, _, key in scored:
        g = pool[key]["group"]
        if g in seen:
            continue
        seen.add(g)
        out.append({**pool[key], "cosine": c})
        if len(out) >= MAX_MATCHES:
            break
    return out


def test_questions() -> list[dict]:
    meta = json.loads(QUESTIONS.read_text())
    return meta["questions"]


def build(sets_dir: Path = SETS) -> dict:
    pool = load_pool(sets_dir)
    docs = {k: p["question"] + " " + p["criteria"] for k, p in pool.items()}
    index = Index(docs)
    tests = test_questions()
    closes = {(p["source"], p["id"]): p["close"] for p in pool.values()}
    snapshot = SNAPSHOT  # resolution_date can be a scheduled date after it (max seen: 2026-12-31)
    rows = []
    for tq in tests:
        key = (tq["source"], tq["id"])
        test = {**tq, "criteria_text": pool[key]["criteria"] if key in pool else ""}
        cands = candidates(test, pool, index)
        tkey = families.template_key(tq["question"])
        rows.append({"id": tq["id"], "source": tq["source"], "group": tq["group"],
                     "freeze": tq["freeze_datetime"][:10], "close": closes.get(key), "outcome": tq["outcome"],
                     "crowd": tq["crowd"],
                     "close_after_snapshot": (closes.get(key) or "9999") > snapshot,
                     "candidates": [{"source": c["source"], "id": c["id"], "question": c["question"],
                                     "known_date": c["known_date"], "outcome": c["outcome"],
                                     "cosine": round(c["cosine"], 4),
                                     "same_series": families.template_key(c["question"]) == tkey}
                                    for c in cands]})
    return {"plan": PLAN, "sets": str(sets_dir.name), "pool": len(pool), "snapshot": snapshot,
            "pool_by_source": dict(Counter(p["source"] for p in pool.values())), "tests": rows}


# ---------------------------------------------------------------- the block


def block(matches: list[dict]) -> str:
    lines = ["Similar questions that resolved before today, most similar first:"]
    for m in matches:
        lines.append(f"- {m['question']} (known by {m['known_date']}): resolved {'Yes' if m['outcome'] else 'No'}")
    lines.append("Treat these as a reference class only where they are genuinely comparable.")
    return "\n".join(lines)


def matches_at(row: dict, threshold: float) -> list[dict]:
    return [c for c in row["candidates"] if c["cosine"] >= threshold][:MAX_MATCHES]


def gapcheck() -> dict:
    """Known date vs ForecastBench's resolution_date on the Metaculus and Manifold test questions' No outcomes."""
    pool = load_pool()
    rows = []
    for t in test_questions():
        if t["source"] not in ("metaculus", "manifold"):
            continue
        p = pool[(t["source"], t["id"])]
        rows.append({"id": t["id"], "outcome": t["outcome"], "question": t["question"], "resolution_date":
                     p["resolution_date"], "close": p["close"], "text_deadline": p["text_deadline"],
                     "known_date": p["known_date"]})
    no = [r for r in rows if r["outcome"] == 0]
    return {"tests": len(rows), "no_outcomes": len(no),
            "known_later_than_resolution_date": sum(r["resolution_date"] < r["known_date"] for r in no),
            "no_parsed_deadline": [r for r in no if r["text_deadline"] is None]}


def draw_pairs(pool_result: dict, seed: str = "round12-pairs", per_band: int = 20) -> dict:
    """The relevance-labelling pairs: per_band random (test, candidate) pairs from each cosine band."""
    tests = {(t["source"], t["id"]): t for t in test_questions()}
    edges = list(CUTOFFS) + [1.01]
    allpairs = [{"test_id": r["id"], "test": tests[(r["source"], r["id"])]["question"], "match": c["question"],
                 "cosine": c["cosine"]} for r in pool_result["tests"] for c in r["candidates"]]
    rng = random.Random(seed)
    out, pop = [], {}
    for lo, hi in zip(edges, edges[1:]):
        band = [p for p in allpairs if lo <= p["cosine"] < hi]
        pop[f"{lo}-{hi}"] = len(band)
        out += [{**p, "band": f"{lo}-{hi}"} for p in rng.sample(band, min(per_band, len(band)))]
    rng.shuffle(out)
    for i, p in enumerate(out):
        p["n"] = i
    return {"seed": seed, "band_population": pop, "pairs": out}


# ---------------------------------------------------------------- threshold (blind relevance labels)

PAIRS = DATA / "round12-pairs.json"
LABELS = {"main": DATA / "round12-labels-main.json", "subagent": DATA / "round12-labels-subagent.json"}
MIN_PRECISION = 0.70


def band_of(cos: float) -> str:
    edges = list(CUTOFFS) + [1.01]
    for lo, hi in zip(edges, edges[1:]):
        if lo <= cos < hi:
            return f"{lo}-{hi}"
    raise ValueError(cos)


def threshold() -> dict:
    """Lowest cut-off at which both labellers' cumulative precision (bands at or above it, each band's sample
    precision weighted by its share of all candidate pairs) is at least MIN_PRECISION."""
    pairs = json.loads(PAIRS.read_text())
    pop = pairs["band_population"]
    labels = {name: {int(k): int(v) for k, v in json.loads(path.read_text())["labels"].items()}
              for name, path in LABELS.items()}
    by_band: dict[str, list[int]] = defaultdict(list)
    for pr in pairs["pairs"]:
        by_band[pr["band"]].append(pr["n"])
    result = {"cutoffs": {}, "band_population": pop}
    for cut in CUTOFFS:
        bands = [b for b in by_band if float(b.split("-")[0]) >= cut]
        entry = {}
        for name, lab in labels.items():
            num = sum(pop[b] * statistics.fmean(lab[n] for n in by_band[b]) for b in bands)
            entry[name] = num / sum(pop[b] for b in bands)
        entry["agreement"] = statistics.fmean(labels["main"][n] == labels["subagent"][n]
                                              for b in bands for n in by_band[b])
        result["cutoffs"][str(cut)] = entry
    ok = [c for c in CUTOFFS if all(result["cutoffs"][str(c)][n] >= MIN_PRECISION for n in labels)]
    result["threshold"] = min(ok) if ok else None
    result["band_precision"] = {name: {b: statistics.fmean(lab[n] for n in ns) for b, ns in by_band.items()}
                                for name, lab in labels.items()}
    return result


# ---------------------------------------------------------------- F1, free predictive check

FOLDS = 10
F1_MIN_GAIN = 0.005


def _logit(p: float) -> float:
    p = min(max(p, 0.01), 0.99)
    return math.log(p / (1 - p))


def _fit(xs: list[list[float]], ys: list[int], ridge: float = 1.0, iters: int = 50) -> list[float]:
    """Logistic regression by Newton steps with a small ridge on the slopes (pure Python)."""
    k = len(xs[0]) + 1
    w = [0.0] * k
    for _ in range(iters):
        g = [0.0] * k
        h = [[0.0] * k for _ in range(k)]
        for x, y in zip(xs, ys):
            z = [1.0] + x
            p = 1 / (1 + math.exp(-max(-30, min(30, sum(a * b for a, b in zip(w, z))))))
            for i in range(k):
                g[i] += (p - y) * z[i]
                for j in range(k):
                    h[i][j] += p * (1 - p) * z[i] * z[j]
        for i in range(1, k):
            g[i] += ridge * w[i]
            h[i][i] += ridge
        step = _solve(h, g)
        w = [a - b for a, b in zip(w, step)]
        if max(abs(x) for x in step) < 1e-8:
            break
    return w


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[piv] = m[piv], m[c]
        for r in range(n):
            if r != c and m[c][c]:
                f = m[r][c] / m[c][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [m[i][n] / m[i][i] for i in range(n)]


def _predict(w: list[float], x: list[float]) -> float:
    z = w[0] + sum(a * b for a, b in zip(w[1:], x))
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def wiki_medians() -> dict[str, float]:
    by: dict[str, list[float]] = defaultdict(list)
    for line in (score.RUNS / "wiki" / "predictions.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("prediction") is not None:
            by[r["id"]].append(float(r["prediction"]))
    return {k: statistics.median(v) for k, v in by.items()}


def decision_set(pool_result: dict, thr: float) -> list[dict]:
    return [r for r in pool_result["tests"] if matches_at(r, thr) and not r["close_after_snapshot"]]


def f1(thr: float) -> dict:
    pool_result = json.loads((OUT / "round12-pool.json").read_text())
    tests = test_questions()
    cl = score.clusters(tests)
    med = wiki_medians()
    rows = [r for r in decision_set(pool_result, thr) if r["id"] in med]
    groups = sorted({cl[r["id"]] for r in rows})
    rng = random.Random("round12-f1")
    order = groups[:]
    rng.shuffle(order)
    fold = {g: i % FOLDS for i, g in enumerate(order)}
    data = []
    for r in rows:
        ms = matches_at(r, thr)
        yes = sum(m["outcome"] for m in ms)
        data.append({"id": r["id"], "y": r["outcome"], "fold": fold[cl[r["id"]]], "crowd": r["crowd"],
                     "x_bot": _logit(med[r["id"]]), "x_match": _logit((yes + 1) / (len(ms) + 2)),
                     "bot": med[r["id"]], "share": (yes + 1) / (len(ms) + 2)})
    preds = {"bot": {}, "bot+matches": {}, "matches": {}}
    specs = {"bot": ["x_bot"], "bot+matches": ["x_bot", "x_match"], "matches": ["x_match"]}
    for f in range(FOLDS):
        train = [d for d in data if d["fold"] != f]
        test = [d for d in data if d["fold"] == f]
        if not test or len({d["y"] for d in train}) < 2:
            continue
        for name, cols in specs.items():
            w = _fit([[d[c] for c in cols] for d in train], [d["y"] for d in train])
            for d in test:
                preds[name][d["id"]] = _predict(w, [d[c] for c in cols])
    ids = [d["id"] for d in data if all(d["id"] in p for p in preds.values())]
    y = {d["id"]: d["y"] for d in data}

    def brier_of(p: dict) -> float:
        return statistics.fmean((p[i] - y[i]) ** 2 for i in ids)

    b = {name: brier_of(p) for name, p in preds.items()}
    b["crowd"] = statistics.fmean((next(d["crowd"] for d in data if d["id"] == i) - y[i]) ** 2 for i in ids)
    b["bot_raw"] = statistics.fmean((next(d["bot"] for d in data if d["id"] == i) - y[i]) ** 2 for i in ids)
    gain = b["bot"] - b["bot+matches"]
    canary = b["matches"] < b["crowd"]
    return {"threshold": thr, "decision_set": len(rows), "clusters": len(groups), "scored": len(ids),
            "gate1_clusters_ok": len(groups) >= 25, "brier_out_of_fold": b, "gain_from_matches": gain,
            "continue": gain >= F1_MIN_GAIN and not canary and len(groups) >= 25,
            "leak_canary_fired": canary,
            "rule": f"continue if the out-of-fold Brier gain from adding the matches' share is >= {F1_MIN_GAIN}, "
                    "the matches alone don't beat the crowd, and the decision set has >= 25 clusters"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["pool", "gapcheck", "pairs", "threshold", "f1"])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.step == "pool":
        result = build()
        path = OUT / "round12-pool.json"
        path.write_text(json.dumps(result, indent=1))
        rows = result["tests"]
        print(json.dumps({k: v for k, v in result.items() if k != "tests"}, indent=1))
        for cut in CUTOFFS:
            m = [r for r in rows if matches_at(r, cut)]
            print(f"cut {cut}: {len(m)} matched test questions, "
                  f"{len({r['group'] for r in m})} groups, close after snapshot {sum(r['close_after_snapshot'] for r in m)}")
        print(f"wrote {path}")
    elif args.step == "gapcheck":
        result = gapcheck()
        (OUT / "round12-gapcheck.json").write_text(json.dumps(result, indent=1))
        print(json.dumps({**result, "no_parsed_deadline": len(result["no_parsed_deadline"])}, indent=1))
    elif args.step == "pairs":  # reproduces the saved draw; never overwrites it
        drawn = draw_pairs(json.loads((OUT / "round12-pool.json").read_text()))
        if PAIRS.exists():
            same = json.loads(PAIRS.read_text())["pairs"] == drawn["pairs"]
            raise SystemExit(f"{PAIRS.name} exists; a fresh draw {'matches' if same else 'DIFFERS FROM'} it")
        PAIRS.write_text(json.dumps(drawn, indent=1))
    elif args.step == "threshold":
        result = threshold()
        path = OUT / "round12-threshold.json"
        path.write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1))
    elif args.step == "f1":
        thr = json.loads((OUT / "round12-threshold.json").read_text())["threshold"]
        if thr is None:
            raise SystemExit("no cut-off reaches the precision bar: the round stops at S0")
        result = f1(thr)
        path = OUT / "round12-f1.json"
        path.write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
