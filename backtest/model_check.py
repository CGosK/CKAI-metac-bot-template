"""
Which model answered (benchmarks/PLAN-refine-round3.md, E3), no model calls.

    uv run python -m backtest.model_check wiki r3-sonnet r3-fable

For each batch, reads the call-log folders named on its launch.txt `call_logs:` lines. Per call file it records
which model wrote the assistant events (message.model) and, where result lines carry them (older Claude Code),
output tokens per model. The forecaster's files are those named after it; the Haiku parser's are counted
separately. Lists forecaster files with no answer or with another model answering. Writes
backtest/out/model-check-<batches>.json.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from backtest import score


def check(batch: str) -> dict:
    launch = (score.RUNS / batch / "launch.txt").read_text()
    first = dict(ln.split(": ", 1) for ln in launch.split("\n\n")[0].splitlines() if ": " in ln)
    model = (first.get("forecaster") or first["helper"].split(" ")[0]).split("/")[-1]  # X2 records a helper
    dirs = [Path(ln.split(": ", 1)[1].strip()) for ln in launch.splitlines() if ln.startswith("call_logs: ")]
    tokens, other_tokens = Counter(), Counter()
    answered, other_answered = Counter(), Counter()  # call files per answering model (assistant events)
    files = no_result = missing_usage = no_answer = 0
    substituted = []
    for d in dirs:
        for f in sorted((d / "calls").glob("*.jsonl")):
            forecaster = f.name.endswith(f"-{model}.jsonl")
            here, results, no_usage, models = Counter(), 0, 0, set()
            for line in f.read_text(errors="replace").splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict) and row.get("type") == "assistant":
                    m = (row.get("message") or {}).get("model")
                    if m and m != "<synthetic>":
                        models.add(m)
                if isinstance(row, dict) and row.get("type") == "result":
                    results += 1
                    no_usage += "model_usage_since_last_result" not in row
                    for m, u in (row.get("model_usage_since_last_result") or {}).items():
                        here[m] += u.get("outputTokens", 0)
            if forecaster:
                files += 1
                tokens.update(here)
                answered.update(models)
                no_result += results == 0
                missing_usage += no_usage
                no_answer += not models
                if any(m != model and n for m, n in here.items()) or any(m != model for m in models):
                    substituted.append(f.name)
            else:
                other_tokens.update(here)
                other_answered.update(models)
    return {"forecaster": model, "call_log_dirs": len(dirs), "forecaster_files": files,
            "forecaster_files_by_answering_model": dict(answered), "forecaster_files_without_answer": no_answer,
            "other_files_by_answering_model": dict(other_answered),
            "forecaster_output_tokens": dict(tokens), "files_without_result": no_result,
            "results_without_usage": missing_usage,
            "files_with_another_model": substituted, "other_calls_output_tokens": dict(other_tokens)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("batches", nargs="+")
    args = parser.parse_args()
    result = {b: check(b) for b in args.batches}
    score.OUT.mkdir(exist_ok=True)
    path = score.OUT / f"model-check-{'+'.join(args.batches)}.json"
    path.write_text(json.dumps(result, indent=1))
    for b, r in result.items():
        print(f"{b}: {r['forecaster_files']} forecaster calls, answered by {r['forecaster_files_by_answering_model']}, "
              f"no answer {r['forecaster_files_without_answer']}, tokens {r['forecaster_output_tokens']}, "
              f"no result {r['files_without_result']}, no usage {r['results_without_usage']}, "
              f"another model {len(r['files_with_another_model'])}; other calls {r['other_files_by_answering_model']}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
