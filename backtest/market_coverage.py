"""
S1, market coverage (benchmarks/PLAN-technique-screen.md): how many closed Fall FutureEval 2026 binary and
multiple-choice questions had a matching prediction market while the question was open. No model calls.

Read-only GETs to public endpoints, no accounts or keys, at least 1 second between requests, and nothing from
the Metaculus questions is sent out: market lists are downloaded by date, status and volume filters and matched
locally. Raw pages are cached under backtest/data/markets-2026-11-28/ (gitignored), so reruns make no requests.

    uv run python -m backtest.market_coverage download     # Polymarket, Manifold, Kalshi series list
    uv run python -m backtest.market_coverage kalshi       # Kalshi markets for the series that match locally
    uv run python -m backtest.market_coverage candidates   # writes candidates.txt in the cache folder
    uv run python -m backtest.market_coverage report       # applies JUDGMENTS, writes out/s1-market-coverage.json

What each platform gives (all lifetime totals, the only volume fields the list endpoints return, so they are
an upper bound on volume at the time):
- Polymarket: Gamma /events/keyset, events with end date on or after Aug 1 and start date on or before Nov 28,
  event volume >= $10k (so only markets that could pass the $10k rule are downloaded), five tags of
  auto-generated short-horizon markets excluded (crypto up-or-down, crypto prices, single sports games, 5- and
  15-minute markets, daily temperature). Liquidity: market `volumeNum` (USD); for a multi-market event matched
  to a multiple-choice question, the event `volume`.
- Manifold: /v0/markets sorted by last update, paged back to Aug 1. Liquidity: `uniqueBettorCount`.
- Kalshi: the full /series list, matched locally; then /markets for the top series per question (only Kalshi's
  own series tickers are sent). Liquidity: `volume_fp`, contracts traded (each pays $1). Markets settled before
  Kalshi's historical cutoff (Sep 29, 2026) are not on the live endpoints; every question opened on or after
  Sep 29, so none of those could have been open at the same time.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
QFILE = ROOT / "data" / "closed-2026-11-27.json"
CACHE = ROOT / "data" / "markets-2026-11-28"
OUT = ROOT / "out" / "s1-market-coverage.json"
TOURNAMENT = "fall-futureeval-2026"
KINDS = ("BinaryQuestion", "MultipleChoiceQuestion")

UA = "market-coverage-check/0.1"
PACE = 1.2  # seconds between any two requests
WINDOW_START = "2026-08-01T00:00:00Z"
WINDOW_END = "2026-11-28T23:59:59Z"

PM_BASE = "https://gamma-api.polymarket.com"
PM_VOLUME_MIN = 10_000
# up-or-down, crypto-prices, games, 5M, 15M, daily-temperature
PM_EXCLUDE_TAGS = (102127, 1312, 100639, 102892, 102467, 103040)
MF_BASE = "https://api.manifold.markets/v0"
KS_BASE = "https://api.elections.kalshi.com/trade-api/v2"
KS_SERIES_PER_Q = 8
KS_SERIES_MIN_SCORE = 0.12
KS_SKIP_FREQ = ("hourly", "fifteen_min")
KS_MAX_PAGES = 10

LIQUID = {"polymarket": 10_000, "kalshi": 10_000, "manifold": 20}
CUTOFF = 0.20  # cosine; every candidate group at or above it, top TOP_N per platform, is judged by hand
TOP_N = 3
BELOW_SAMPLE = 30
SEED = 20261128


# ---------------------------------------------------------------- download


class Refused(Exception):
    pass


_last = [0.0]


def _log(platform: str, url: str, status: int, nbytes: int) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE / "requests.log", "a") as f:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        f.write(f"{stamp}\t{platform}\t{status}\t{nbytes}\t{url}\n")


def http_get(platform: str, url: str):
    for attempt in range(4):
        wait = PACE - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        req = urllib.request.Request(
            url, headers={"User-Agent": UA, "Accept": "application/json", "Accept-Encoding": "gzip"}
        )
        retry_after = None
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                status, body, enc = r.status, r.read(), r.headers.get("Content-Encoding")
        except urllib.error.HTTPError as e:
            status, body, enc = e.code, e.read(), e.headers.get("Content-Encoding")
            retry_after = e.headers.get("Retry-After")
        except (urllib.error.URLError, TimeoutError) as e:
            status, body, enc = 0, str(e).encode(), None
        _last[0] = time.time()
        _log(platform, url, status, len(body))
        if enc == "gzip":
            body = gzip.decompress(body)
        if status == 200:
            return json.loads(body)
        if status in (0, 429, 500, 502, 503, 504):
            delay = float(retry_after) if retry_after and retry_after.isdigit() else 15 * 3**attempt
            print(f"  {platform} {status}, backing off {delay:.0f}s", file=sys.stderr)
            time.sleep(delay)
            continue
        raise Refused(f"{platform} {status}: {body[:300]!r}")
    raise Refused(f"{platform}: gave up after retries ({url})")


def cached(platform: str, name: str, url: str):
    path = CACHE / platform / f"{name}.json.gz"
    if path.exists():
        with gzip.open(path, "rt") as f:
            return json.load(f)["data"]
    data = http_get(platform, url)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump({"url": url, "fetched_utc": stamp, "data": data}, f)
    tmp.rename(path)
    return data


def dl_polymarket() -> None:
    params = [
        ("limit", 100),
        ("end_date_min", WINDOW_START),
        ("start_date_max", WINDOW_END),
        ("volume_min", PM_VOLUME_MIN),
    ] + [("exclude_tag_id", t) for t in PM_EXCLUDE_TAGS]
    cursor, i, n = None, 0, 0
    while True:
        q = params + ([("after_cursor", cursor)] if cursor else [])
        d = cached("polymarket", f"events-{i:04d}", f"{PM_BASE}/events/keyset?{urllib.parse.urlencode(q)}")
        n += len(d.get("events") or [])
        cursor = d.get("next_cursor")
        print(f"  polymarket page {i}: {n} events", file=sys.stderr)
        if not cursor or not d.get("events"):
            break
        i += 1


def dl_manifold() -> None:
    stop_ms = _ts(WINDOW_START) * 1000
    before, i, prev_last = None, 0, None
    while True:
        url = f"{MF_BASE}/markets?limit=1000&sort=updated-time&order=desc"
        if before:
            url += f"&before={before}"
        d = cached("manifold", f"markets-{i:04d}", url)
        if not d:
            break
        if prev_last is not None and d[0]["lastUpdatedTime"] > prev_last + 60_000:
            raise Refused(f"manifold: page {i} restarted above the previous page; cursor moved")
        prev_last = d[-1]["lastUpdatedTime"]
        print(f"  manifold page {i}: back to {_iso(prev_last / 1000)}", file=sys.stderr)
        if prev_last < stop_ms or len(d) < 1000:
            break
        before = d[-1]["id"]
        i += 1


def dl_kalshi_series() -> None:
    cached("kalshi", "series", f"{KS_BASE}/series")


def dl_kalshi_markets(tickers: list[str]) -> dict:
    trunc = {}
    for s in tickers:
        cursor, i = None, 0
        while True:
            q = [("series_ticker", s), ("min_close_ts", int(_ts(WINDOW_START))), ("mve_filter", "exclude"),
                 ("limit", 1000)] + ([("cursor", cursor)] if cursor else [])
            d = cached("kalshi", f"markets-{s}-{i:03d}", f"{KS_BASE}/markets?{urllib.parse.urlencode(q)}")
            cursor = d.get("cursor")
            if not cursor or not d.get("markets"):
                break
            i += 1
            if i >= KS_MAX_PAGES:
                trunc[s] = i
                break
    return trunc


# ---------------------------------------------------------------- time helpers


def _ts(s) -> float | None:
    if s is None or s == "":
        return None
    if isinstance(s, (int, float)):
        return s / 1000 if s > 1e11 else float(s)
    s = s.strip().replace(" ", "T")
    if s.endswith("+00"):
        s = s[:-3] + "+00:00"
    s = s.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _iso(t: float | None) -> str | None:
    return None if t is None else datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- load


def load_questions() -> list[dict]:
    rows = json.loads(QFILE.read_text())["questions"]
    qs = []
    for r in rows:
        if r["tournament"] != TOURNAMENT or r["kind"] not in KINDS:
            continue
        d = r["data"]
        qs.append({
            "post": d["id_of_post"],
            "page_url": d["page_url"],
            "kind": "binary" if r["kind"] == "BinaryQuestion" else "multiple_choice",
            "text": d["question_text"],
            "options": d.get("options") or [],
            "open": _ts(d["open_time"]),
            "close": _ts(d["close_time"]),
            "resolve": _ts(d.get("scheduled_resolution_time")),
        })
    qs.sort(key=lambda q: (q["open"], q["post"]))
    return qs


def _pages(platform: str, prefix: str) -> list:
    out = []
    for p in sorted((CACHE / platform).glob(f"{prefix}*.json.gz")):
        with gzip.open(p, "rt") as f:
            out.append(json.load(f)["data"])
    return out


def load_polymarket() -> list[dict]:
    """One row per market, with its event."""
    rows, seen = [], set()
    for page in _pages("polymarket", "events-"):
        for e in page.get("events") or []:
            for m in e.get("markets") or []:
                if m["id"] in seen:
                    continue
                seen.add(m["id"])
                start = _ts(m.get("startDate")) or _ts(m.get("createdAt")) or _ts(e.get("startDate"))
                if m.get("closed"):
                    end = _ts(m.get("closedTime")) or _ts(m.get("endDate"))
                else:
                    end = None  # still trading
                title = e.get("title") or ""
                qtext = m.get("question") or ""
                rows.append({
                    "platform": "polymarket",
                    "group": f"pm-event-{e['id']}",
                    "group_title": title,
                    "id": m["id"],
                    "title": qtext,
                    "sub": m.get("groupItemTitle") or "",
                    "doc": f"{title} {qtext}" if qtext.lower() != title.lower() else title,
                    "url": f"https://polymarket.com/event/{e.get('slug')}",
                    "start": start,
                    "end": end,
                    "liq": float(m.get("volumeNum") or m.get("volume") or 0),
                    "group_liq": float(e.get("volume") or 0),
                    "desc": (m.get("description") or e.get("description") or "")[:600],
                })
    return rows


def load_manifold() -> list[dict]:
    rows, seen = [], set()
    for page in _pages("manifold", "markets-"):
        for m in page:
            if m["id"] in seen:
                continue
            seen.add(m["id"])
            rows.append({
                "platform": "manifold",
                "group": f"mf-{m['id']}",
                "group_title": m["question"],
                "id": m["id"],
                "title": m["question"],
                "sub": m.get("outcomeType", ""),
                "doc": m["question"],
                "url": m.get("url"),
                "start": _ts(m.get("createdTime")),
                "end": _ts(m.get("closeTime")),
                "liq": float(m.get("uniqueBettorCount") or 0),
                "group_liq": float(m.get("uniqueBettorCount") or 0),
                "desc": f"volume M{m.get('volume', 0):.0f}, resolved={m.get('isResolved')}",
                "updated": _ts(m.get("lastUpdatedTime")),
            })
    return rows


def load_kalshi_series() -> list[dict]:
    p = CACHE / "kalshi" / "series.json.gz"
    with gzip.open(p, "rt") as f:
        return json.load(f)["data"]["series"]


def load_kalshi(series_titles: dict) -> list[dict]:
    rows, seen = [], set()
    for page in _pages("kalshi", "markets-"):
        for m in page.get("markets") or []:
            if m["ticker"] in seen:
                continue
            seen.add(m["ticker"])
            ev = m.get("event_ticker", "")
            ser = ev.split("-")[0]
            sub = m.get("yes_sub_title") or m.get("subtitle") or ""
            title = m.get("title") or ""
            rows.append({
                "platform": "kalshi",
                "group": f"ks-{ev}",
                "group_title": f"{series_titles.get(ser, ser)}: {title}",
                "id": m["ticker"],
                "title": f"{title} [{sub}]" if sub else title,
                "sub": sub,
                "doc": f"{series_titles.get(ser, '')} {title} {sub}",
                "url": f"https://kalshi.com/markets/{ser.lower()}",
                "start": _ts(m.get("open_time")),
                "end": _ts(m.get("close_time")),
                "liq": float(m.get("volume_fp") or m.get("volume") or 0),
                "group_liq": None,
                "desc": (m.get("rules_primary") or "")[:600],
            })
    sums = defaultdict(float)
    for r in rows:
        sums[r["group"]] += r["liq"]
    for r in rows:
        r["group_liq"] = sums[r["group"]]
    return rows


# ---------------------------------------------------------------- matching

STOP = set("""
a an the of in on at to for by with from and or not no be is are was were will would shall should can could
than then that this these those it its as into over under before after during between any all each other
another more most less least first second new next what which who whom whose when where how many much
does do did has have had there their they them he she his her you your we our us if per about up down out
yes again still only also just above below least at reach end ending date day days week weeks month months
year years number value price according officially reported report announce announced 2024 2025 2026 2027
2028 january february march april may june july august september october november december jan feb mar apr
jun jul aug sep sept oct nov dec half q1 q2 q3 q4 quarter
""".split())


SHORT_OK = {"ai", "uk", "eu", "f1", "nz", "un", "pm", "gp", "ev"}
DEMONYM = {
    "brazilian": "brazil", "british": "uk", "britain": "uk", "german": "germany", "french": "france",
    "japanese": "japan", "iranian": "iran", "israeli": "israel", "ukrainian": "ukraine", "russian": "russia",
    "chinese": "china", "spanish": "spain", "argentine": "argentina", "argentinian": "argentina",
    "turkish": "turkey", "senegalese": "senegal", "gambian": "gambia", "haitian": "haiti", "thai": "thailand",
    "european": "eu", "californian": "california", "texan": "texas", "pakistani": "pakistan",
    "indian": "india", "zealand": "nz",
}


def tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    out = []
    for t in re.findall(r"[a-z0-9]+", text):
        if t in STOP or t.isdigit() or (len(t) < 3 and t not in SHORT_OK):
            continue
        t = DEMONYM.get(t, t)
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


def qdoc(q: dict) -> str:
    opts = [o for o in q["options"] if not re.fullmatch(r"[\W\d_]*(or (less|more|fewer)|\+)?[\W\d_]*", o)]
    return q["text"] + " " + " ".join(opts)


class Index:
    def __init__(self, docs: list[str]):
        self.vecs = []
        df = Counter()
        toks = [tokens(d) for d in docs]
        for t in toks:
            df.update(set(t))
        n = len(docs)
        self.idf = {w: math.log((n + 1) / (c + 0.5)) for w, c in df.items()}
        self.post = defaultdict(list)
        for i, t in enumerate(toks):
            v = self._vec(t)
            self.vecs.append(v)
            for w, x in v.items():
                self.post[w].append((i, x))

    def _vec(self, toks: list[str]) -> dict:
        tf = Counter(toks)
        v = {w: (1 + math.log(c)) * self.idf.get(w, math.log(2)) for w, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / norm for w, x in v.items()}

    def query(self, text: str, allowed=None) -> dict[int, float]:
        qv = self._vec([t for t in tokens(text)])
        acc = defaultdict(float)
        for w, x in qv.items():
            for i, y in self.post.get(w, ()):
                if allowed is None or allowed(i):
                    acc[i] += x * y
        return acc


def overlaps(m: dict, q: dict) -> bool:
    if m["start"] is not None and m["start"] > q["close"]:
        return False
    if m["end"] is not None and m["end"] < q["open"]:
        return False
    return True


def kalshi_series_choice(qs: list[dict]) -> tuple[list[str], dict]:
    series = [s for s in load_kalshi_series() if s.get("frequency") not in KS_SKIP_FREQ]
    idx = Index([s.get("title") or "" for s in series])
    chosen, per_q = [], {}
    for q in qs:
        # Union of the best series by question text alone and by text plus options, so long option lists
        # (names, companies) don't crowd out the event itself.
        top = {}
        for doc, k in ((q["text"], KS_SERIES_PER_Q), (qdoc(q), KS_SERIES_PER_Q // 2)):
            sc = idx.query(doc)
            for i, s in sorted(sc.items(), key=lambda kv: -kv[1])[:k]:
                if s >= KS_SERIES_MIN_SCORE:
                    top[i] = max(top.get(i, 0.0), s)
        top = sorted(top.items(), key=lambda kv: -kv[1])
        per_q[q["post"]] = [(series[i]["ticker"], round(s, 3)) for i, s in top]
        for t, _ in per_q[q["post"]]:
            if t not in chosen:
                chosen.append(t)
    return chosen, per_q


def all_markets() -> list[dict]:
    titles = {s["ticker"]: s.get("title") or "" for s in load_kalshi_series()}
    return load_polymarket() + load_manifold() + load_kalshi(titles)


def candidates(qs: list[dict], rows: list[dict]) -> dict:
    """Per question and platform: candidate groups sorted by best market score (open at the time only)."""
    by_plat = defaultdict(list)
    for r in rows:
        by_plat[r["platform"]].append(r)
    out = {q["post"]: {} for q in qs}
    for plat, prow in by_plat.items():
        idx = Index([r["doc"] for r in prow])
        for q in qs:
            sc = idx.query(qdoc(q), allowed=lambda i, q=q: overlaps(prow[i], q))
            groups = defaultdict(list)
            for i, s in sc.items():
                groups[prow[i]["group"]].append((s, prow[i]))
            ranked = sorted(groups.values(), key=lambda g: -max(s for s, _ in g))
            out[q["post"]][plat] = [sorted(g, key=lambda x: -x[0]) for g in ranked[:20]]
    return out


def _k(x: float) -> str:
    return f"{x / 1e6:.1f}M" if x >= 1e6 else f"{x / 1e3:.0f}k" if x >= 1e3 else f"{x:.0f}"


def _fmt_group(g: list) -> str:
    s0, m0 = g[0]
    end = _iso(m0["end"])[2:10] if m0["end"] else "open"
    start = _iso(m0["start"])[2:10] if m0["start"] else "?"
    gt = m0["group_title"][:70]
    mt = m0["title"][:95] if m0["title"].lower() != m0["group_title"].lower() else ""
    tag = {"polymarket": "PM", "kalshi": "KS", "manifold": "MF"}[m0["platform"]]
    more = f" +{len(g) - 1}" if len(g) > 1 else ""
    return (f"  {tag} {s0:.2f} {m0['group']} [{_k(m0['group_liq'])}] {gt}"
            + (f" :: {mt} ({_k(m0['liq'])})" if mt else "") + f" {start}..{end}{more}")


def _above(groups: list) -> tuple[list, list]:
    above = [g for g in groups[:TOP_N] if g[0][0] >= CUTOFF]
    below = [g for g in groups if not any(g is a for a in above)]
    return above, below


def cmd_candidates() -> None:
    qs = load_questions()
    rows = all_markets()
    cands = candidates(qs, rows)
    rng = random.Random(SEED)
    sample = sorted(rng.sample([q["post"] for q in qs], BELOW_SAMPLE))
    lines = [f"cutoff {CUTOFF}, top {TOP_N} groups per platform; markets loaded: "
             + ", ".join(f"{k} {v}" for k, v in Counter(r['platform'] for r in rows).items())]
    n_above = 0
    for q in qs:
        lines.append("")
        lines.append(f"Q {q['post']} {q['kind'][:2]} {_iso(q['open'])[2:16]}..{_iso(q['close'])[11:16]} "
                     f"res {(_iso(q['resolve']) or '')[2:10]} | {q['text']}")
        if q["options"]:
            lines.append(f"  options: {q['options']}")
        for plat in ("polymarket", "kalshi", "manifold"):
            above, _ = _above(cands[q["post"]].get(plat) or [])
            n_above += len(above)
            lines.extend(_fmt_group(g) for g in above)
        if q["post"] in sample:
            lines.append("  -- below cutoff (sample) --")
            for plat in ("polymarket", "kalshi", "manifold"):
                _, below = _above(cands[q["post"]].get(plat) or [])
                lines.extend(_fmt_group(g) for g in below[:5])
    (CACHE / "candidates.txt").write_text("\n".join(lines) + "\n")
    (CACHE / "below-sample.json").write_text(json.dumps(sample))
    print(f"wrote {CACHE / 'candidates.txt'}: {n_above} candidate groups above cutoff; sample {len(sample)}")


def cmd_show(groups: list[str], desc: bool) -> None:
    """Print every market in the named groups (for judging)."""
    rows = all_markets()
    for gid in groups:
        ms = [r for r in rows if r["group"] == gid or r["id"] == gid]
        for m in sorted(ms, key=lambda r: (r["end"] or 9e12, r["title"])):
            end = _iso(m["end"])[:16] if m["end"] else "open"
            print(f"{m['group']} | {m['id']} | liq {m['liq']:.0f} | {_iso(m['start'])[:16] if m['start'] else '?'}"
                  f"..{end} | {m['title'][:150]}")
        if ms:
            print(f"   url {ms[0]['url']} | group_liq {ms[0]['group_liq']:.0f} | {ms[0]['group_title'][:150]}")
            if desc:
                print("   desc:", ms[0]["desc"].replace("\n", " ")[:600])


# ---------------------------------------------------------------- judgments (my reading of candidates.txt)

# post id -> list of (level, platform, market or group id, how found, note). level is "match" or "related".
# A multiple-choice question matched to a whole multi-outcome event uses the event group id (liquidity is then
# the event total). how: "candidate" (in the top list above the cutoff), "below_cutoff" (only in the listing
# below the cutoff, sampled questions only), "targeted" (a local regex search of the downloaded titles after the
# candidate review; nothing is sent out). Questions with no entry are "none".
# Match rule used: same event and threshold (or a close one), the market's window (from when the question opened)
# starts and ends within about a week of the question's, and the market was open while the question was open.
# Otherwise "related". A complement (e.g. "ceasefire holds" for "war resumes") counts as the same event.
M, R = "match", "related"
PM, KS, MF = "polymarket", "kalshi", "manifold"
C, B, T = "candidate", "below_cutoff", "targeted"
JUDGMENTS: dict[int, list[tuple[str, str, str, str, str]]] = {
    # ---- binary
    45844: [(R, MF, "quIpzhlEEs", C, "demolished during Trump's presidency (to 2029), not before 2027"),
            (R, KS, "KXKENNEDYDEMOVOTE-27-27JAN01", C, "board vote to demolish in 2026, not demolition")],
    45848: [(R, PM, "pm-event-511422", B, "per-country 'any Ebola case in 2026', not >100 Bundibugyo cases"),
            (R, MF, "tgZqNznhpc", B, ">100 Ebola cases in the US in 2026: one country only")],
    45875: [(R, KS, "KXCASESSION-27JAN01-AL1", C, "any California special session, not one on AI")],
    45883: [(M, PM, "4959105", T, "Trump meets with Putin by November 30 (= before Dec 1)"),
            (R, PM, "pm-event-73871", C, "meet in 2026 (to Dec 31)"),
            (R, KS, "KXTRUMPMEETING-27JAN01-NVPUT", C, "meet in person before 2027 (to Dec 31)"),
            (R, MF, "CMrDTyCMD5l9MNyR6pqC", C, "meet in person in 2026 (to Dec 31)")],
    45953: [(R, PM, "665369", C, "approval hits 35% in 2026: threshold, not a new low in late October"),
            (R, KS, "KXTRUMPAPPROVALBELOW-26DEC31-36", C, "below 36% during 2026: threshold, not a new low"),
            (R, MF, "8tpQA9Qh5n", C, "how low will approval get in 2026")],
    45962: [(R, PM, "4840148", C, "Grok 4.8+ released by Nov 30 (question: before Nov 15); by-Oct-31 market 6k"),
            (R, MF, "RlI6hyuNpU", C, "Grok 4.8+ release date buckets")],
    45968: [(R, MF, "EhygAquULU", C, "any Haitian election before end of 2026 (question: first round by Dec 14)")],
    46043: [(R, MF, "6lr1uchv7i", C, "IDF fully withdraws from Gaza by end of 2026, not the Yellow Line")],
    46055: [(R, PM, "5091440", C, "chopsticks catch the Flight 15 booster: one flight, not any before 2027"),
            (R, MF, "URs0CAhlIZ", C, "booster catch attempt on Flight 15")],
    46057: [(R, KS, "KXAAAGASED-26NOV03-5.00", C, "AAA average above $5.00 on Election Day, not reaching $5 before it"),
            (R, MF, "y6pdOuuScQ", C, "AAA average hits $4.50 before the election")],
    46058: [(M, PM, "5686980", T, "complement of 'US x Iran ceasefire continues through Nov 8' (question: US resumes "
                                  "air campaign before Nov 10)")],
    46095: [(R, MF, "qg6Ql2nUEO", T, "National Guard at polling places in the midterms: narrower than armed "
                                     "officers or troops")],
    46194: [(R, PM, "pm-event-867162", C, "peak RONI of the 2026-27 El Nino, not the Aug-Oct value"),
            (R, PM, "pm-event-744088", C, "super El Nino this winter"),
            (R, MF, "P0QQAtgRlh", C, "strongest El Nino on record")],
    46197: [(R, PM, "2761616", T, "wealth tax defeats opposing propositions (the highest-vote rule); can't verify "
                                  "the Metaculus resolution, criteria not in the data"),
            (R, PM, "pm-event-64731", C, "billionaire tax passes"),
            (R, KS, "KXCAWEALTHTAX-26", C, "billionaire tax passes"),
            (R, MF, "9nsyLEANnz", C, "billionaire tax passes")],
    46200: [(M, KS, "KXTRUMPUFC-26NOV-DJT", C, "Will Donald Trump attend UFC 334")],
    46207: [(R, PM, "6172749", B, "WTI hits $130 in November: WTI not Brent, one month"),
            (R, MF, "lQs0uqS89C", C, "Brent closes above $100 at month end")],
    46273: [(M, PM, "4852543", C, "SSI public model released by Dec 31, 2026"),
            (R, PM, "4852542", C, "by Nov 30"),
            (R, MF, "Ughh98tC9h", C, "SSI first product date buckets")],
    46286: [(M, PM, "6422298", T, "November 2026 hottest on record, but NASA GISS data, not Copernicus"),
            (R, MF, "q68phStPls", C, "2026 warmest year")],
    46316: [(M, PM, "4867452", T, "next US-Iran senior diplomatic meeting by Dec 31 (open since Sep 22 with no "
                                  "meeting, so Nov 3 to Dec 31 at question time)"),
            (R, PM, "pm-event-841086", T, "who attends US-Iran talks by Dec 31 (per person)")],
    46339: [(R, MF, "ZgU8h6QcPu", C, "Clancy stands trial again (to 2029), not the DA announcing a retrial")],
    46348: [(R, KS, "KXFRANCE493-27JAN01", C, "49.3 on the 2027 budget before Jan 1 (question: before Dec 18)")],
    46352: [(R, PM, "pm-event-1328444", T, "sale price of one Van Gogh lot at auction")],
    46355: [(R, MF, "akmODH1RHxgm45FB1IKQ", T, "Long March 10 (not 10A) first reaches orbit")],
    46429: [(R, PM, "1170144", C, "US officially declares war on Iran by Dec 31; the US-Iran ceasefire markets "
                                  "had closed before the question opened"),
            (R, MF, "pUncsZnp2u", C, "US and Iran at war on Jan 1, 2027")],
    46451: [(R, PM, "5194533", C, "Putin visits US by Dec 31 (counts November too; question: December only)"),
            (R, KS, "KXPUTINUSA-26SEP21-JAN01", C, "Putin visits US before 2027"),
            (R, MF, "Q2Ilz5Zyug", C, "Putin visits the USA in 2026")],
    46483: [(R, PM, "665369", C, "approval hits 35% in 2026: threshold, not a new low in late December"),
            (R, KS, "KXTRUMPAPPROVALBELOW-26DEC31-36", C, "below 36% during 2026"),
            (R, MF, "8tpQA9Qh5n", C, "how low will approval get in 2026")],
    46497: [(M, PM, "5609864", C, "Ilhan Omar federally charged by Dec 31 (question also counts civil "
                                  "immigration charges)"),
            (M, KS, "KXFEDERALCHARGE-27JAN01-IOMA", C, "Ilhan Omar charged with any crime before 2027"),
            (R, PM, "5745720", T, "denaturalization case filed by Dec 31"),
            (R, MF, "dgcqy22z25", C, "criminal or civil case by end of 2027")],
    46505: [(M, PM, "3862800", C, "complement of 'Russia captures Dobropillia by Dec 31'")],
    46632: [(R, PM, "pm-event-85704", C, "per-person 'announce a presidential run before 2027'"),
            (R, KS, "KXNEWSOMRUN-28-27JAN01", B, "Newsom announces before 2027: one person")],
    46717: [(R, PM, "pm-event-73897", T, "per-person 'leave the Trump administration before 2027'; the question's "
                                         "list of officials is not in the data, can't verify overlap"),
            (R, KS, "ks-KXTRUMPADMINLEAVE-26DEC31", T, "per-person 'out before 2027'; can't verify overlap")],
    46751: [(M, PM, "7344187", T, "Trump speaks to Putin by Dec 31 (listed Nov 25)"),
            (R, MF, "CMrDTyCMD5l9MNyR6pqC", C, "meet in person in 2026 (no phone calls)")],
    # ---- multiple choice
    45845: [(R, PM, "pm-event-805328", C, "who is first to leave the Burnham cabinet, not how many"),
            (R, KS, "ks-KXUKCABOUT-BURNN28JAN01", C, "who is next to leave the Burnham cabinet"),
            (R, MF, "2pdn71q6fc", C, "any UK cabinet member leaves this quarter")],
    45849: [(R, PM, "pm-event-478299", C, "championship winner, not number of games"),
            (R, KS, "ks-KXCHESSWORLDCHAMPION-CHESS26", C, "championship winner"),
            (R, MF, "luc5dZNRgL", C, "how the championship ends")],
    45959: [(R, KS, "ks-KXSPACEXCOUNT-26OCT", C, "all SpaceX launches in October, not Falcon in the second half"),
            (R, PM, "pm-event-149882", C, "SpaceX launches in 2026"),
            (R, MF, "9lgyCh5Atd", B, "SpaceX launches in October")],
    45964: [(R, KS, "ks-KXJUDGECOUNT-26OCT", C, "any federal judges confirmed in October; the November event "
                                                "opened Nov 1, after the question closed")],
    45966: [(R, MF, "yddLRtcE5g", C, "which drivers win a Grand Prix this year (multi-answer)")],
    45969: [(R, PM, "pm-event-956929", C, "30-year yield hits thresholds up to 6.00% before 2027 (intraday, no "
                                          "lower side)"),
            (R, MF, "y6httQzuZd", C, "30-year above 6% before 2027")],
    46000: [(M, PM, "pm-event-45915", C, "Brazil presidential election winner"),
            (M, MF, "qUIpIulZcs", C, "Lula wins (two-option question)")],
    46045: [(R, PM, "pm-event-435884", C, "coalition composition; no 'none before January' outcome"),
            (R, PM, "pm-event-431465", T, "next NZ prime minister"),
            (R, KS, "ks-KXNEWZEALANDPARLI-26DEC31", C, "which party wins the election"),
            (R, MF, "RSq90NOgRQ", C, "which main party forms a government; no timing outcome")],
    46185: [(M, PM, "pm-event-528018", C, "TIME Person of the Year 2026"),
            (M, KS, "ks-KXTIME-26", C, "TIME Person of the Year 2026"),
            (M, MF, "2z9QdLUL2Q", T, "TIME Person of the Year 2026")],
    46208: [(R, PM, "5100024", T, "any US bank failure by Dec 31 (from Sep 28)"),
            (R, MF, "sl6UZAyPl0", C, "9 or more US bank failures in 2026")],
    46323: [(R, PM, "pm-event-1138701", B, "most seats, not most votes"),
            (R, KS, "ks-KXSPAINPARLI-27", B, "who wins the election"),
            (R, MF, "dssO0cOpPU", C, "which party wins the election")],
    46343: [(R, PM, "pm-event-556382", C, "top lab on the overall text leaderboard at end of December, not "
                                          "creative writing on Dec 1"),
            (R, PM, "pm-event-1040632", T, "top lab on the text leaderboard at end of November")],
    46344: [(R, PM, "pm-event-1124934", C, "Theodore Roosevelt arrives in CENTCOM by dates up to Nov 30"),
            (R, PM, "pm-event-1124935", T, "number of carriers in CENTCOM on Nov 30")],
    46346: [(M, MF, "hzCCQSL869", C, "Pantone 2027 colour")],
    46450: [(M, PM, "pm-event-1262075", C, "Anthropic IPO date, one market per day"),
            (R, PM, "pm-event-549019", C, "Anthropic IPO by date")],
    46468: [(R, PM, "pm-event-990168", C, "Gambia election winner, not the margin"),
            (R, KS, "ks-KXTHEGAMBIAPRES-26", C, "Gambia election winner")],
    46469: [(R, KS, "ks-KXSPACEXCOUNT-26NOV", C, "all SpaceX launches in November, not Falcon in the second half"),
            (R, PM, "pm-event-149882", C, "SpaceX launches in 2026")],
    46625: [(R, MF, "N09dPQ058O", C, "count at end of 2026 (question: Dec 18)")],
    46630: [(R, KS, "ks-KXMPOXCOUNT-27JAN01", C, "clade Ib cases during 2026 with strikes 10 to 40; question "
                                                 "bins cumulative clade I cases at 210 to 370")],
    46757: [(M, PM, "pm-event-556382", T, "top AI lab on the text leaderboard at end of December (question: "
                                          "Dec 27)"),
            (M, KS, "ks-KXLLM1-26DEC31", T, "best AI on Dec 31, 2026")],
    46758: [(M, PM, "pm-event-808659", C, "second-largest company on Dec 31 (question: Dec 29)"),
            (R, PM, "pm-event-1302856", C, "second-largest on Nov 30")],
}


def cmd_report() -> None:
    qs = load_questions()
    rows = all_markets()
    by_id = {(r["platform"], r["id"]): r for r in rows}
    by_group = defaultdict(list)
    for r in rows:
        by_group[(r["platform"], r["group"])].append(r)
    sample = set(json.loads((CACHE / "below-sample.json").read_text()))
    known = {q["post"] for q in qs}
    if set(JUDGMENTS) - known:
        raise SystemExit(f"judgments for unknown posts: {set(JUDGMENTS) - known}")
    rank = {"none": 0, "related": 1, "match": 2}
    per_q = []
    for q in qs:
        entries = []
        for level, plat, mid, how, note in JUDGMENTS.get(q["post"], []):
            assert level in ("match", "related") and how in ("candidate", "below_cutoff", "targeted"), (q, mid)
            m = by_id.get((plat, mid))
            if m is not None:
                liq, url, title, field = m["liq"], m["url"], m["title"], "market"
                ms = [m]
            else:
                ms = by_group.get((plat, mid))
                if not ms:
                    raise SystemExit(f"unknown market {plat} {mid} for {q['post']}")
                m = ms[0]
                liq, url, title, field = m["group_liq"], m["url"], m["group_title"], "event"
            if not any(overlaps(x, q) for x in ms):
                raise SystemExit(f"{plat} {mid} not open while {q['post']} was open")
            entries.append({
                "level": level,
                "platform": plat,
                "market_id": mid,
                "url": url,
                "title": title,
                "liquidity": round(liq, 2),
                "liquidity_field": {
                    "polymarket": "volumeNum (USD, lifetime)" if field == "market" else "event volume (USD, lifetime)",
                    "kalshi": "volume_fp (contracts, lifetime)" if field == "market"
                    else "sum of volume_fp over the event's markets (contracts, lifetime)",
                    "manifold": "uniqueBettorCount (lifetime)",
                }[plat],
                "liquid": liq >= LIQUID[plat],
                "found_by": how,
                "note": note,
            })
        best = max((e["level"] for e in entries), key=lambda x: rank[x], default="none")
        per_q.append({
            "page_url": q["page_url"],
            "kind": q["kind"],
            "question": q["text"],
            "open_time": _iso(q["open"]),
            "close_time": _iso(q["close"]),
            "matched": best,
            "liquid_match": any(e["level"] == "match" and e["liquid"] for e in entries),
            "liquid_match_or_related": any(e["liquid"] for e in entries),
            "liquid_match_from_candidates_only": any(
                e["level"] == "match" and e["liquid"] and e["found_by"] == "candidate" for e in entries),
            "markets": entries,
            "in_below_cutoff_sample": q["post"] in sample,
        })

    def share(rows_, pred):
        n = len(rows_)
        k = sum(1 for r in rows_ if pred(r))
        return {"n": n, "k": k, "share": round(k / n, 4) if n else None}

    def has(r, plat=None, level=None, liquid=None):
        return any((plat is None or e["platform"] == plat) and (level is None or e["level"] == level)
                   and (liquid is None or e["liquid"] == liquid) for e in r["markets"])

    totals = {}
    for kind in ("binary", "multiple_choice"):
        sub = [r for r in per_q if r["kind"] == kind]
        t = {
            "liquid_match": share(sub, lambda r: r["liquid_match"]),
            "liquid_match_from_candidate_list_only": share(sub, lambda r: r["liquid_match_from_candidates_only"]),
            "liquid_match_or_liquid_related": share(sub, lambda r: r["liquid_match_or_related"]),
            "match_any_liquidity": share(sub, lambda r: r["matched"] == "match"),
            "match_or_related_any_liquidity": share(sub, lambda r: r["matched"] != "none"),
            "per_platform": {
                plat: {
                    "liquid_match": share(sub, lambda r, p=plat: has(r, p, "match", True)),
                    "liquid_match_or_related": share(sub, lambda r, p=plat: has(r, p, None, True)),
                    "match_any_liquidity": share(sub, lambda r, p=plat: has(r, p, "match")),
                }
                for plat in ("polymarket", "kalshi", "manifold")
            },
        }
        totals[kind] = t
    samp = [r for r in per_q if r["in_below_cutoff_sample"]]

    def missed(r, how, liquid_match=False):
        found = [e for e in r["markets"] if e["found_by"] == how]
        cand = [e for e in r["markets"] if e["found_by"] == "candidate"]
        if liquid_match:
            return any(e["level"] == "match" and e["liquid"] for e in found) and not any(
                e["level"] == "match" and e["liquid"] for e in cand)
        return bool(found) and not cand

    miss = {
        "sample_size": len(samp),
        "sampled_questions": sorted(int(r["page_url"].rsplit("/", 1)[1]) for r in samp),
        "questions_where_only_below_cutoff_listing_had_a_match_or_related": sum(
            missed(r, "below_cutoff") for r in samp),
        "questions_where_a_liquid_match_was_only_below_cutoff": sum(
            missed(r, "below_cutoff", True) for r in samp),
        "questions_where_targeted_search_added_a_liquid_match": sum(missed(r, "targeted", True) for r in samp),
        "all_120_targeted_search_added_a_liquid_match": {
            kind: sum(missed(r, "targeted", True) for r in per_q if r["kind"] == kind)
            for kind in ("binary", "multiple_choice")
        },
    }
    b = totals["binary"]["liquid_match"]
    out = {
        "method": {
            "questions": f"{TOURNAMENT}, binary and multiple choice, from {QFILE.name}",
            "window": [WINDOW_START, WINDOW_END],
            "match": "same event and threshold (or a close one, complements allowed), the market's window (from the "
                     "question's open time) starts and ends within about a week of the question's, and the market "
                     "was open at some time between the question's open_time and close_time",
            "related": "same event or quantity with a different threshold, window, data source or granularity "
                       "(weaker evidence); proxies for a different event are not counted",
            "liquid": "Polymarket volumeNum >= $10k, Kalshi volume_fp >= 10k contracts, Manifold "
                      "uniqueBettorCount >= 20; lifetime totals (the list endpoints give no volume at a date), "
                      "so an upper bound on liquidity at the time",
            "candidates": f"TF-IDF cosine on titles, cutoff {CUTOFF}, top {TOP_N} groups per platform; Kalshi "
                          f"markets fetched only for the top {KS_SERIES_PER_Q} series per question by series title",
            "polymarket_filter": f"events with volume >= ${PM_VOLUME_MIN:,}, tags excluded {list(PM_EXCLUDE_TAGS)}",
            "judging": "one reader (Claude), no model calls; Metaculus resolution_criteria were null in the "
                       "data, so judgments use the question title only",
        },
        "totals": totals,
        "miss_estimate": miss,
        "rule": {
            "threshold": 0.15,
            "binary_liquid_match_share": b["share"],
            "says": "build a live market lookup" if b["share"] is not None and b["share"] >= 0.15
                    else "report and don't build",
        },
        "questions": per_q,
    }
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: out[k] for k in ("totals", "miss_estimate", "rule")}, indent=1))


def cmd_counts() -> None:
    c = Counter()
    for line in (CACHE / "requests.log").read_text().splitlines():
        c[line.split("\t")[1]] += 1
    print(dict(c))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["download", "kalshi", "candidates", "report", "counts", "show"])
    ap.add_argument("groups", nargs="*", help="for show: group or market ids")
    ap.add_argument("--desc", action="store_true", help="for show: print the first description")
    a = ap.parse_args()
    if a.cmd == "show":
        cmd_show(a.groups, a.desc)
        return
    if a.cmd == "download":
        for name, fn in (("polymarket", dl_polymarket), ("manifold", dl_manifold), ("kalshi", dl_kalshi_series)):
            try:
                fn()
            except Refused as e:
                print(f"REFUSED {name}: {e}", file=sys.stderr)
    elif a.cmd == "kalshi":
        tickers, per_q = kalshi_series_choice(load_questions())
        (CACHE / "kalshi-series-choice.json").write_text(json.dumps(per_q, indent=1))
        print(f"{len(tickers)} Kalshi series to fetch", file=sys.stderr)
        try:
            trunc = dl_kalshi_markets(tickers)
            if trunc:
                print(f"truncated series: {trunc}", file=sys.stderr)
        except Refused as e:
            print(f"REFUSED kalshi: {e}", file=sys.stderr)
    elif a.cmd == "candidates":
        cmd_candidates()
    elif a.cmd == "report":
        cmd_report()
    else:
        cmd_counts()


if __name__ == "__main__":
    main()
