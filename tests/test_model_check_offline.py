"""backtest/model_check.py reads the answering model from assistant events (result lines no longer carry
modelUsage in current Claude Code)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtest import model_check, score  # noqa: E402


def _call(path, model):
    rows = [{"type": "system", "subtype": "init"},
            {"type": "assistant", "message": {"model": model, "usage": {}}},
            {"type": "result", "subtype": "success", "is_error": False}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_reads_assistant_models_and_flags_another_model(tmp_path, monkeypatch):
    runs, logs = tmp_path / "runs", tmp_path / "logs"
    (runs / "b1").mkdir(parents=True)
    (logs / "calls").mkdir(parents=True)
    (runs / "b1" / "launch.txt").write_text(f"forecaster: claude-cli/claude-opus-5-5\ncall_logs: {logs}\n")
    _call(logs / "calls" / "0001-plain-claude-opus-5-5.jsonl", "claude-opus-5-5")
    _call(logs / "calls" / "0002-plain-claude-opus-5-5.jsonl", "claude-opus-4-8")  # a fallback answered
    _call(logs / "calls" / "0003-plain-claude-haiku-5-5.jsonl", "claude-haiku-5-5")  # the parser
    (logs / "calls" / "0004-plain-claude-opus-5-5.jsonl").write_text('{"type": "result"}\n')  # no answer
    monkeypatch.setattr(score, "RUNS", runs)
    r = model_check.check("b1")
    assert r["forecaster_files"] == 3
    assert r["forecaster_files_by_answering_model"] == {"claude-opus-5-5": 1, "claude-opus-4-8": 1}
    assert r["forecaster_files_without_answer"] == 1
    assert r["files_with_another_model"] == ["0002-plain-claude-opus-5-5.jsonl"]
    assert r["other_files_by_answering_model"] == {"claude-haiku-5-5": 1}
