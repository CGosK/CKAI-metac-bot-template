"""
Free check of the Metaculus bot-benchmarking project (project 32979, access granted to the CKAI account Dec 2026).
Read-only GETs, no forecasts, no posts, no model calls.

Lists every post in the project and prints aggregate metadata only: counts by question type and status, how many
show a resolution, a community prediction and resolution criteria, and the open and resolve date ranges. Raw pages
are saved under backtest/data/benchmark-32979/ (gitignored) so later steps make no requests.

The token (METACULUS_BENCHMARK_TOKEN, the CKAI user's; falls back to METACULUS_TOKEN) comes from the environment
and is never printed or saved. Chris runs it:

    uv run --env-file .env python -m backtest.benchmark_probe           # list the project
    uv run --env-file .env python -m backtest.benchmark_probe detail    # full records of 3 resolved posts
    uv run --env-file .env python -m backtest.benchmark_probe export    # the project's data export (zip of CSVs)

The question views hide closed questions' content from this token. Metaculus grants bot-benchmarking data through
UserDataAccess, which its download-data views check (github.com/Metaculus/metaculus utils/views.py,
validate_data_request; projects/urls.py "projects/<id>/download-data/").
"""

from __future__ import annotations

import collections
import json
import os
import sys
import time
from pathlib import Path

import requests

PROJECT = 32979
API = "https://www.metaculus.com/api/posts/"
OUT = Path(__file__).parent / "data" / f"benchmark-{PROJECT}"
WAIT = 4.0  # seconds between requests, as Metaculus's own client


def fetch_all(token: str) -> list[dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    posts, offset, page = [], 0, 0
    while True:
        r = requests.get(API, params={"tournaments": PROJECT, "limit": 100, "offset": offset,
                                      "with_cp": "true", "include_descriptions": "true"},
                         headers={"Authorization": f"Token {token}"}, timeout=60)
        if r.status_code != 200:
            sys.exit(f"page {page}: HTTP {r.status_code}")  # no body: it could echo request details
        data = r.json()
        (OUT / f"page-{page:03d}.json").write_text(json.dumps(data))
        results = data.get("results") or []
        posts += results
        if not data.get("next") or not results:
            return posts
        offset += len(results)
        page += 1
        time.sleep(WAIT)


def questions(post: dict) -> list[dict]:
    if post.get("question"):
        return [post["question"]]
    group = post.get("group_of_questions") or {}
    return list(group.get("questions") or [])


def has_cp(q: dict) -> bool:
    for agg in (q.get("aggregations") or {}).values():
        if isinstance(agg, dict) and agg.get("latest"):
            return True
    return False


FIELDS = ("resolution", "resolution_criteria", "description", "fine_print")


def detail(token: str) -> None:
    """Fetch the detail view of the first three resolved non-group posts from the saved list, and report which
    fields are filled (presence and length only)."""
    pages = sorted(OUT.glob("page-*.json"))
    if not pages:
        sys.exit("run the list step first")
    posts = [p for f in pages for p in json.loads(f.read_text())["results"]]
    ids = [p["id"] for p in posts if p.get("question") and p["question"].get("status") == "resolved"][:3]
    for i, pid in enumerate(ids):
        if i:
            time.sleep(WAIT)
        r = requests.get(f"{API}{pid}/", params={"with_cp": "true"},
                         headers={"Authorization": f"Token {token}"}, timeout=60)
        if r.status_code != 200:
            print(f"post {pid}: HTTP {r.status_code}")
            continue
        post = r.json()
        (OUT / f"detail-{pid}.json").write_text(json.dumps(post))
        q = post.get("question") or {}
        filled = {k: (len(str(q[k])) if q.get(k) not in (None, "") else 0) for k in FIELDS}
        print(f"post {pid} ({q.get('type')}): resolution {'shown' if q.get('resolution') not in (None, '') else 'empty'}, "
              f"community prediction {'shown' if has_cp(q) else 'empty'}, field lengths {filled}")


def export(token: str) -> None:
    """Download the project's data export once; print file names, columns and row counts only."""
    import csv
    import io
    import zipfile

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "export.zip"
    if not path.exists():
        r = requests.get(f"https://www.metaculus.com/api/projects/{PROJECT}/download-data/",
                         params={"aggregation_methods": "recency_weighted", "include_scores": "true"},
                         headers={"Authorization": f"Token {token}"}, timeout=600)
        if r.status_code != 200:
            kind = r.headers.get("content-type", "?").split(";")[0]
            why = ""
            if kind == "application/json":
                try:
                    why = json.dumps(r.json())[:300]  # the server's reason, e.g. a permission message
                except ValueError:
                    pass
            elif "cloudflare" in r.headers.get("server", "").lower() or "cf-ray" in r.headers:
                why = "response from Cloudflare (request blocked before reaching Metaculus)" if kind == "text/html" else ""
            sys.exit(f"export: HTTP {r.status_code} ({kind}) {why}")
        path.write_bytes(r.content)
    csv.field_size_limit(10**9)
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            rows = list(csv.reader(io.TextIOWrapper(z.open(name), encoding="utf-8")))
            print(f"{name}: {max(len(rows) - 1, 0)} rows; columns {rows[0] if rows else []}")
            if rows and "Resolution" in rows[0]:
                i = rows[0].index("Resolution")
                print(f"  rows with a resolution: {sum(1 for r in rows[1:] if len(r) > i and r[i].strip())}")


def main() -> None:
    # Access was granted to the user "CKAI"; METACULUS_TOKEN is the bot account (CKAI-Bot), which can't export.
    token = os.environ.get("METACULUS_BENCHMARK_TOKEN") or os.environ.get("METACULUS_TOKEN", "")
    if not token or token.lower().startswith(("your", "xxx", "placeholder")):
        sys.exit("METACULUS_TOKEN isn't set; run with: uv run --env-file .env python -m backtest.benchmark_probe")
    if sys.argv[1:] == ["detail"]:
        return detail(token)
    if sys.argv[1:] == ["export"]:
        return export(token)
    posts = fetch_all(token)
    qs = [q for p in posts for q in questions(p)]
    c = collections.Counter
    print(f"posts {len(posts)}, questions {len(qs)} (group posts: {sum(1 for p in posts if p.get('group_of_questions'))})")
    print("type:", dict(c(q.get("type") for q in qs)))
    print("status:", dict(c(q.get("status") for q in qs)))
    print("resolution shown:", sum(1 for q in qs if q.get("resolution") not in (None, "")))
    print("community prediction shown:", sum(1 for q in qs if has_cp(q)))
    print("resolution criteria shown:", sum(1 for q in qs if q.get("resolution_criteria")))
    for key in ("open_time", "actual_resolve_time"):
        vals = sorted(str(q.get(key))[:10] for q in qs if q.get(key))
        print(f"{key}: {vals[0]} to {vals[-1]} ({len(vals)})" if vals else f"{key}: none")
    print("projects seen:", dict(c(str((p.get("projects") or {}).get("tournament", [{}])[0].get("name", "?"))
                                    if (p.get("projects") or {}).get("tournament") else "?" for p in posts)))
    print(f"raw pages saved to {OUT}")


if __name__ == "__main__":
    main()
