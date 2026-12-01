"""
Weekly audit of the live bot (PLAN-january-setup v2, R6). Read-only: no model
calls, no forecasts, nothing posted.

    uv run --group integrations python -m backtest.audit --fetch   # read the tournaments, check workflows
    uv run python -m backtest.audit review.json [more.json]         # audit outcome tables already on disk

With --fetch it builds metaculus-bot-review's outcome table for the FutureEval and
MiniBench tournaments (ids as the bot resolves them: AI_COMPETITION_ID, MINIBENCH_ID
or the library's), including questions the bot never forecast, for questions that
opened in the last --days days. Read-only Metaculus API calls with the bot's token.
(The review workflow's `--resolved-since` table lists only questions the bot
forecast, so it can't show missed ones.) It adds what that tool's summary leaves out:
- scores by question family (backtest/families.py title rules) and by type;
- binary calibration: forecast bins against how often they resolved Yes;
- coverage: questions that closed in the last 7 days without a forecast from the bot;
- cost and minutes per question, from the run traces in the bot's comments;
- an AskNews estimate against the free tier's 1,000 calls a month;
- with --fetch, the forecasting workflows' state: GitHub turns off scheduled
  workflows in a public repo after 60 days without activity, and a run of
  failures means questions are being missed.

Writes a Markdown note to backtest/out/audit-<date>.md (gitignored) and prints it.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from backtest import families

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "backtest" / "out"
DATA = ROOT / "backtest" / "data" / "audit"
REPO = "CGosK/CKAI-metac-bot-template"
FORECASTING_WORKFLOWS = ("run_bot_on_tournament.yaml", "run_bot_on_minibench.yaml")
ASKNEWS_MONTHLY_CAP = 1000
BINS = (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0)


def load(paths: list[Path]) -> list[dict]:
    """Questions from one or more review files, deduplicated by question id (later files win)."""
    by_id: dict[int, dict] = {}
    for path in paths:
        table = json.loads(path.read_text())
        for q in table.get("questions", []):
            by_id[q["question_id"]] = q
    return list(by_id.values())


def _score(q: dict, metric: str) -> float | None:
    value = (q.get("scores") or {}).get(metric)
    return value if isinstance(value, (int, float)) else None


def _mean(values: list[float]) -> str:
    return f"{statistics.fmean(values):+.1f}" if values else "n/a"


def scores_by(questions: list[dict], key) -> list[tuple[str, int, str, str]]:
    """(group, scored questions, mean spot peer, mean spot baseline) per group, largest first."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for q in questions:
        if _score(q, "spot_peer_score") is not None:
            groups[key(q)].append(q)
    rows = []
    for name, qs in groups.items():
        peer = [_score(q, "spot_peer_score") for q in qs]
        base = [s for s in (_score(q, "spot_baseline_score") for q in qs) if s is not None]
        rows.append((name, len(qs), _mean(peer), _mean(base)))  # type: ignore[arg-type]
    return sorted(rows, key=lambda r: (-r[1], r[0]))


def family_of(q: dict) -> str:
    return families.classify(q.get("title") or "")


def calibration(questions: list[dict]) -> list[tuple[str, int, str, str]]:
    """(bin, n, mean forecast, share resolved Yes) for resolved binary questions."""
    cells: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for q in questions:
        if q.get("question_type") != "binary" or q.get("resolution") not in ("yes", "no"):
            continue
        p = (q.get("forecast") or {}).get("probability_yes")
        if not isinstance(p, (int, float)):
            continue
        i = next(i for i in range(len(BINS) - 1) if p < BINS[i + 1] or i == len(BINS) - 2)
        cells[i].append((p, q["resolution"] == "yes"))
    rows = []
    for i in sorted(cells):
        ps, ys = zip(*cells[i])
        rows.append((f"{BINS[i]:.1f}-{BINS[i + 1]:.1f}", len(ps), f"{statistics.fmean(ps):.2f}",
                     f"{sum(ys) / len(ys):.2f}"))
    return rows


COVERAGE_DAYS = 7


def _time(raw: str | None) -> datetime | None:
    if not raw:
        return None
    when = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def coverage(questions: list[dict], now: datetime) -> tuple[int, int, list[str]]:
    """(questions that closed in the last COVERAGE_DAYS days, how many the bot forecast,
    urls of the rest). Rows from a tournament listing carry "close_time"; outcome rows
    from review files have the spot-scoring time instead. Annulled questions are left out."""
    since = now - timedelta(days=COVERAGE_DAYS)
    closed = [q for q in questions if q.get("resolution") != "annulled"
              and (t := _time(q.get("close_time") or q.get("spot_scoring_time"))) is not None and since <= t <= now]
    missed = [q["url"] for q in closed if not q.get("forecasted")]
    return len(closed), len(closed) - len(missed), missed


def run_costs(questions: list[dict]) -> tuple[int, str, str]:
    """(questions with a run trace, mean cost per question, mean minutes per question)."""
    costs, minutes = [], []
    for q in questions:
        traces = q.get("traces") or []
        if not traces:
            continue
        last = max(traces, key=lambda t: t.get("run_time") or "")
        if isinstance(last.get("cost"), (int, float)):
            costs.append(last["cost"])
        if isinstance(last.get("minutes"), (int, float)):
            minutes.append(last["minutes"])
    cost = f"{statistics.fmean(costs):.3f}" if costs else "n/a"
    mins = f"{statistics.fmean(minutes):.1f}" if minutes else "n/a"
    return len(costs), cost, mins


def asknews_estimate(questions: list[dict], calls_per_question: float | None, now: datetime) -> str:
    """Forecasts in the last 30 days times the measured calls per question, against the monthly cap."""
    since = now - timedelta(days=30)
    recent = sum(1 for q in questions
                 if q.get("forecasted") and (t := _time(q.get("forecast_time"))) is not None and t >= since)
    if calls_per_question is None:
        return f"{recent} questions forecast in the last 30 days (pass --asknews-calls-per-question to estimate calls)."
    calls = recent * calls_per_question
    return (f"{recent} questions forecast in the last 30 days x {calls_per_question:g} calls = about "
            f"{calls:.0f} of {ASKNEWS_MONTHLY_CAP} AskNews calls a month ({calls / ASKNEWS_MONTHLY_CAP:.0%}). "
            "Only the audited tournaments' questions count here; the AskNews dashboard has the true count.")


# Conclusions that mean a run broke. "cancelled" isn't one: with a 5-minute schedule
# GitHub cancels the pending run a newer one replaces, routinely.
FAILED = ("failure", "timed_out", "startup_failure")


def workflow_health(runs_by_workflow: dict[str, list[dict]], states: dict[str, str], now: datetime) -> list[str]:
    """Problems with the forecasting workflows: not active, no recent success, failures in the last week."""
    problems = []
    for wf in FORECASTING_WORKFLOWS:
        state = states.get(wf)
        if state != "active":
            problems.append(f"{wf}: state is {state or 'unknown'} (scheduled runs don't happen unless active)")
        runs = runs_by_workflow.get(wf, [])
        week = [r for r in runs if _when(r) and now - _when(r) <= timedelta(days=7)]
        failed = [r for r in week if r.get("conclusion") in FAILED]
        if failed:
            problems.append(f"{wf}: {len(failed)} of {len(week)} runs in the last 7 days didn't succeed")
        ok = [r for r in runs if r.get("conclusion") == "success" and _when(r)]
        if not ok:
            problems.append(f"{wf}: no successful run in the listing")
        elif now - max(_when(r) for r in ok) > timedelta(hours=1):  # type: ignore[type-var]
            problems.append(f"{wf}: last success over an hour ago")
    return problems


def _when(run: dict) -> datetime | None:
    return _time(run.get("createdAt"))


def worst(questions: list[dict], n: int = 10) -> list[tuple[str, str, str, str]]:
    scored = [q for q in questions if _score(q, "spot_peer_score") is not None]
    scored.sort(key=lambda q: _score(q, "spot_peer_score"))  # type: ignore[arg-type,return-value]
    return [(f"{_score(q, 'spot_peer_score'):+.1f}", family_of(q), q.get("question_type") or "?",
             f"[{(q.get('title') or '')[:70]}]({q['url']})") for q in scored[:n]]


def _table(header: tuple[str, ...], rows: list[tuple]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def report(questions: list[dict], now: datetime, calls_per_question: float | None = None,
           health: list[str] | None = None, listing: list[dict] | None = None) -> str:
    """`listing`, when given (--fetch), is every listed question with its forecast flag: coverage comes
    from it; scores, cost and the AskNews count come from `questions` (the bot's outcomes)."""
    total, forecast, missed = coverage(listing if listing is not None else questions, now)
    traced, cost, mins = run_costs(questions)
    resolved = [q for q in questions if _score(q, "spot_peer_score") is not None]
    lines = [f"# Bot audit, {now.date().isoformat()}", ""]
    if health is not None:
        lines += ["## Workflows", ""]
        lines += [f"- {p}" for p in health] if health else ["- Both forecasting workflows active, recent runs fine."]
        lines.append("")
    lines += [
        "## Coverage and cost", "",
        f"- Closed in the last {COVERAGE_DAYS} days: {total} questions, {forecast} forecast by the bot; "
        f"{len(resolved)} scored questions in the table.",
        f"- Missed (closed without a forecast): {len(missed)}" + (": " + ", ".join(missed[:10]) if missed else "."),
        f"- Cost per question (litellm estimate, last run): {cost} over {traced} questions; minutes: {mins}.",
        f"- AskNews: {asknews_estimate(questions, calls_per_question, now)}", "",
        "## Spot scores by family", "",
        *_table(("family", "n", "spot peer", "spot baseline"), scores_by(questions, family_of)), "",
        "## Spot scores by type", "",
        *_table(("type", "n", "spot peer", "spot baseline"),
                scores_by(questions, lambda q: q.get("question_type") or "unknown")), "",
        "## Binary calibration", "",
        *_table(("forecast bin", "n", "mean forecast", "resolved Yes"), calibration(questions)), "",
        "## Worst spot peer scores", "",
        *_table(("spot peer", "family", "type", "question"), worst(questions)), "",
        "Read the worst ones with the review-bot skill before changing anything.", "",
    ]
    return "\n".join(lines)


def _gh_json(*args: str) -> list[dict]:
    out = subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def fetch_workflows(now: datetime) -> list[str]:
    """The forecasting workflows' state and last 7 days of runs (read-only gh calls). One
    query per day: GitHub returns at most 1,000 runs for a date-filtered listing, and a
    5-minute schedule makes about 288 a day."""
    states = {Path(w.get("path", "")).name: w.get("state", "") for w in
              _gh_json("workflow", "list", "--all", "-R", REPO, "--json", "path,state")}
    runs: dict[str, list[dict]] = {}
    problems = []
    for wf in FORECASTING_WORKFLOWS:
        runs[wf], failed_days = [], 0
        for back in range(8):  # today and the 7 days before; workflow_health keeps the last 7 x 24 hours
            day = (now - timedelta(days=back)).date().isoformat()
            try:
                runs[wf] += _gh_json("run", "list", "--all", "-R", REPO, "-w", wf, "-L", "1000", "--created", day,
                                     "--json", "conclusion,createdAt")
            except subprocess.CalledProcessError:
                failed_days += 1  # every day failing: not on GitHub (reported as not active, no successful run)
        if 0 < failed_days < 8:
            problems.append(f"{wf}: {failed_days} of 8 daily run listings failed; counts are partial")
    return problems + workflow_health(runs, states, now)


def _listing_row(q) -> dict:
    """A listed question with what coverage needs."""
    close = q.close_time
    return {"question_id": q.id_of_question, "post_id": q.id_of_post, "url": q.page_url,
            "forecasted": bool(q.already_forecasted), "resolution": q.resolution_string,
            "close_time": close.isoformat() if close else None}


def _save_json(path: Path, data) -> None:
    """Written through a temporary file, so an interrupted write can't corrupt it."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def fetch_outcomes(now: datetime, days: int) -> Path:
    """Every FutureEval and MiniBench question that opened in the last `days` days, from
    the tournament listings (enough for coverage), plus metaculus-bot-review's outcomes
    for the bot's own questions, one request each (the client waits about 4 seconds
    between requests), with the run traces from the bot's comments for cost. Outcomes
    whose questions have all resolved are cached in backtest/data/audit/outcomes-cache.json
    (saved after each post) and not fetched again. A post that fails is skipped and
    named in the table. The table is saved, never overwritten."""
    import asyncio

    import ckai_bot  # loads the bot's .env (the Metaculus token) and resolves the tournament ids
    from forecasting_tools.helpers.metaculus_client import ApiFilter
    from metaculus_bot_review.client import ReviewClient
    from metaculus_bot_review.outcomes import OutcomeTable, QuestionOutcome, get_outcomes_for_posts
    from metaculus_bot_review.traces import attach_traces

    DATA.mkdir(parents=True, exist_ok=True)
    cache_path = DATA / "outcomes-cache.json"
    cache: dict[str, list[dict]] = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    client = ReviewClient()
    listing: list[dict] = []
    outcomes: list[dict] = []
    failed: list[str] = []
    for kind in ("futureeval", "minibench"):
        # open_time is filtered by the API (close_time only locally, after paging through
        # the whole tournament); windows are hours long, so opening dates stand in.
        api_filter = ApiFilter(allowed_tournaments=[ckai_bot.tournament_id(kind)],
                               open_time_gt=now - timedelta(days=days + 1), group_question_mode="unpack_subquestions")
        listed = asyncio.run(client.get_questions_matching_filter(api_filter, num_questions=1000,
                                                                  error_if_question_target_missed=False))
        listing += [_listing_row(q) for q in listed]
        for post_id in dict.fromkeys(q.id_of_post for q in listed if q.already_forecasted):
            key = str(post_id)
            if key in cache:
                outcomes += cache[key]
                continue
            try:
                fetched = [o.model_dump(mode="json") for o in get_outcomes_for_posts([post_id], client)]
            except Exception as exc:
                failed.append(f"post {post_id}: {exc.__class__.__name__}")
                continue
            outcomes += fetched
            if fetched and all(o.get("resolution") for o in fetched):
                cache[key] = fetched  # resolved: final (re-resolutions are rare and not refetched)
                _save_json(cache_path, cache)
    try:
        table = OutcomeTable(generated_at=now, user_id=client.get_current_user_id(),
                             questions=[QuestionOutcome.model_validate(o) for o in outcomes])
        attach_traces(table, client)  # about 10 comment-page requests
        outcomes = [o.model_dump(mode="json") for o in table.questions]
    except Exception as exc:
        failed.append(f"run traces: {exc.__class__.__name__}")
    out = DATA / f"outcomes-{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    _save_json(out, {"generated_at": now.isoformat(), "days": days, "failed": failed,
                     "listing": listing, "questions": outcomes})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("reviews", nargs="*", type=Path, help="outcome-table JSON files (default: --fetch)")
    parser.add_argument("--fetch", action="store_true", help="read the tournaments and check the workflows")
    parser.add_argument("--days", type=int, default=60,
                        help="--fetch: questions that opened in the last this many days (default 60, at least 8)")
    parser.add_argument("--asknews-calls-per-question", type=float, default=None,
                        help="AskNews calls per question, measured in the first dry run")
    args = parser.parse_args()
    if args.days < COVERAGE_DAYS + 1:
        parser.error(f"--days must be at least {COVERAGE_DAYS + 1}, to cover the {COVERAGE_DAYS}-day coverage window")
    now = datetime.now(timezone.utc)
    health, listing = None, None
    paths = list(args.reviews)
    if args.fetch or not paths:
        health = fetch_workflows(now)
        fetched = fetch_outcomes(now, args.days)
        table = json.loads(fetched.read_text())
        listing = table["listing"]
        health += [f"Audit fetch skipped {f}" for f in table["failed"]]
        paths.append(fetched)
    note = report(load(paths) if paths else [], now, args.asknews_calls_per_question, health, listing)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"audit-{now.date().isoformat()}.md"
    out.write_text(note)
    print(note)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
