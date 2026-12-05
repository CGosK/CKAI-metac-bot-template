"""D1: the closed-question drill's launch record and summary. No model calls.
Plan: benchmarks/PLAN-before-dec5.md.

    uv run python -m backtest.drill launch drill-1      # writes backtest/runs/drill-1/launch.txt (never overwrites)
    (run ckai_bot.py --mode closed_questions ... --results backtest/runs/drill-1/results.jsonl,
     with its log saved to backtest/runs/drill-1/run.log)
    uv run python -m backtest.drill summary drill-1     # per-type outcomes, guard triggers, calls

The summary reads results.jsonl (one line per question, from ckai_bot.write_drill_results),
run.log (the bot's log) and the claude-cli call logs the run names in its log.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RUNS = ROOT / "backtest" / "runs"
OUT = ROOT / "backtest" / "out"
PLAN = ROOT / "benchmarks" / "PLAN-before-dec5.md"
SETTINGS = (
    "FORECASTER_MODELS",
    "PARSER_MODEL",
    "SUMMARIZER_MODEL",
    "RESEARCHER_MODEL",
    "WIKI_RESEARCH",
    "WIKI_HELPER_MODEL",
    "PREDICTIONS_PER_QUESTION",
    "PROMPT_VERSION",
    "PROMPT_EVIDENCE",
    "REASONING_EFFORT",
    "FORECASTER_MAX_TOKENS",
    "BINARY_POOL",
)
URL = r"https://www\.metaculus\.com/questions/\d+/?"
G2_FAILED = "Guard G2: units mismatch suspected"  # in a prediction's error after the re-parse failed
G1_FAILED = "Guard G1: still failing after the re-parse"


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def launch(batch: str, command: str) -> Path:
    folder = RUNS / batch
    path = folder / "launch.txt"
    if path.exists():
        raise SystemExit(f"{_rel(path)} exists; runs are never overwritten. Pick a new batch name.")
    folder.mkdir(parents=True, exist_ok=True)
    try:
        version = subprocess.run(["claude", "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        version = "unknown"
    import dotenv

    dotenv.load_dotenv(ROOT / ".env")  # as ckai_bot does; only the model settings below are written
    lines = [f"command: {command}"]
    lines += [f"{var}: {os.getenv(var, '')}" for var in SETTINGS]
    lines += [
        f"claude_code_version: {version}",
        f"git_head: {_git('rev-parse', 'HEAD')}",
        f"git_dirty: {bool(_git('status', '--porcelain', '--untracked-files=no'))}",
        f"utc_start: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"plan: {PLAN.name}",
        f"plan_sha256: {hashlib.sha256(PLAN.read_bytes()).hexdigest() if PLAN.exists() else 'missing'}",
        "label: exploratory robustness drill (dry run, closed questions, research fetched after close)",
    ]
    path.write_text("\n".join(lines) + "\n")
    print(path.read_text())
    return path


def _calls(log_text: str) -> Counter:
    """claude-cli calls by (mode, model), from the call-log folders the run names."""
    counts: Counter = Counter()
    for folder in sorted(set(re.findall(r"claude-cli call logs: (\S+)", log_text))):
        for f in Path(folder).expanduser().glob("*.jsonl"):
            parts = f.stem.split("-", 2)  # NNNN-mode-model
            if len(parts) == 3:
                counts[(parts[1], parts[2])] += 1
    return counts


def summary(batch: str) -> dict:
    folder = RUNS / batch
    rows = [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines() if line.strip()]
    log_text = (folder / "run.log").read_text(errors="replace") if (folder / "run.log").exists() else ""
    kind_of = {r["url"].rstrip("/"): r["type"] for r in rows}

    by_type: dict = defaultdict(Counter)
    lost, failed = [], []
    for r in rows:
        t = by_type[r["type"]]
        t["questions"] += 1
        dropped = sum(e.count(G2_FAILED) for e in [r.get("error", ""), *r.get("errors", [])])
        if dropped:
            t["predictions dropped by G2 after re-parse"] += dropped
        dropped_g1 = sum(e.count(G1_FAILED) for e in [r.get("error", ""), *r.get("errors", [])])
        if dropped_g1:
            t["predictions dropped by G1 after re-parse"] += dropped_g1
        if r["lost"]:
            t["lost"] += 1
            lost.append({"url": r["url"], "type": r["type"], "error": r["error"][:600]})
            continue
        t["published (dry run)"] += 1
        if r["errors"]:
            t["with failed predictions"] += 1
            t["failed predictions"] += len(r["errors"])
            failed.append({"url": r["url"], "type": r["type"], "errors": [e[:300] for e in r["errors"]]})
        t["minutes"] += r["minutes"] or 0

    events: dict = defaultdict(Counter)
    patterns = {
        # Warning lines only: the error text is repeated in later summaries and banners.
        "G1 re-parse": r"Guard G1: (" + URL + r"): .*; re-parsing\.$",
        "G1 rescaled": r"Guard G1: option probabilities for (" + URL + r") summed to",
        "G1 read Option_ lines": r"Guard G1: read the Option_ lines for (" + URL + r") in question order",
        "G1 Option_ lines unusable": r"Guard G1: the Option_ lines for (" + URL + r") don't make a forecast",
        "G2 flag": r"Guard G2: units mismatch suspected for (" + URL + r"): .*; re-parsing\.$",
        "G2 fixed by re-parse": r"Guard G2: the re-parse for (" + URL + r") fixed",
        "Wikipedia failed": r"Wikipedia research failed for (" + URL + r")",
        "Wikipedia past deadline": r"Wikipedia research for (" + URL + r") ran past",
    }
    for name, pattern in patterns.items():
        for url in re.findall(pattern, log_text, flags=re.M):
            events[kind_of.get(url.rstrip("/"), "unknown")][name] += 1
    other = Counter()
    for name, pattern in {
        "usage guard pauses": r"Usage guard pause",
        "prediction errors logged": r"Encountered errors while predicting",
        "research errors logged": r"Encountered errors while researching",
        "Wikipedia off for the run": r"Wikipedia research off for the rest of this run",
    }.items():
        other[name] = len(re.findall(pattern, log_text))

    report = {
        "batch": batch,
        "by_type": {k: dict(v) for k, v in sorted(by_type.items())},
        "guard_and_research_events": {k: dict(v) for k, v in sorted(events.items())},
        "log_counts": dict(other),
        "claude_cli_calls": {f"{mode} {model}": n for (mode, model), n in sorted(_calls(log_text).items())},
        "lost": lost,
        "failed_predictions": failed,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{batch}-summary.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k not in ("lost", "failed_predictions")}, indent=1))
    print(f"lost: {len(lost)}; questions with failed predictions: {len(failed)}; details in {_rel(out)}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["launch", "summary"])
    parser.add_argument("batch")
    parser.add_argument("--run-command", default="", help="launch: the command the run will use")
    args = parser.parse_args()
    if args.command == "launch":
        launch(args.batch, args.run_command)
    else:
        summary(args.batch)


if __name__ == "__main__":
    main()
