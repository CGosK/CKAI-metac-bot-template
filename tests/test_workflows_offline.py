"""
The bot workflows pass every setting the bot reads. A missing line here means
a GitHub secret or variable is set but never reaches the bot.

Run with:  uv run --with pytest python -m pytest tests -q
"""

from __future__ import annotations

from pathlib import Path

import pytest

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"
BOT_WORKFLOWS = [
    "test_bot.yaml",
    "run_bot_on_tournament.yaml",
    "run_bot_on_minibench.yaml",
    "run_bot_on_metaculus_cup.yaml",
]

REQUIRED = {
    "METACULUS_TOKEN": "secrets",
    "OPENROUTER_API_KEY": "secrets",
    "ASKNEWS_API_KEY": "secrets",
    "ASKNEWS_CLIENT_ID": "secrets",
    "ASKNEWS_SECRET": "secrets",
    "FORECASTER_MODELS": "vars",
    "RESEARCHER_MODEL": "vars",
    "SUMMARIZER_MODEL": "vars",
    "PARSER_MODEL": "vars",
    "PREDICTIONS_PER_QUESTION": "vars",
    "REASONING_EFFORT": "vars",
    "FORECASTER_MAX_TOKENS": "vars",
    "WIKI_RESEARCH": "vars",
    "WIKI_HELPER_MODEL": "vars",
    "CREDIT_FLOOR_USD": "vars",
    "NUMERIC_PERCENTILES": "vars",
    "NUMERIC_TAIL_FLOOR": "vars",
    "BINARY_POOL": "vars",
}

# MiniBench may use its own research settings, falling back to the shared ones.
MINIBENCH_OVERRIDES = {"RESEARCHER_MODEL", "WIKI_RESEARCH"}

# Each scheduled workflow runs one mode and passes its tournament's id override.
SCHEDULED = {
    "run_bot_on_tournament.yaml": ("--mode futureeval", "AI_COMPETITION_ID"),
    "run_bot_on_minibench.yaml": ("--mode minibench", "MINIBENCH_ID"),
    "run_bot_on_metaculus_cup.yaml": ("--mode metaculus_cup", "METACULUS_CUP_ID"),
}


@pytest.mark.parametrize("workflow", BOT_WORKFLOWS)
def test_workflow_passes_every_setting(workflow):
    text = (WORKFLOWS / workflow).read_text()
    for name, source in REQUIRED.items():
        line = f"{name}: ${{{{ {source}.{name} }}}}"
        if workflow == "run_bot_on_minibench.yaml" and name in MINIBENCH_OVERRIDES:
            line = f"{name}: ${{{{ vars.MINIBENCH_{name} || vars.{name} }}}}"
        assert line in text, f"{workflow} doesn't pass {name}"


@pytest.mark.parametrize("workflow", sorted(SCHEDULED))
def test_scheduled_workflows_run_one_mode_with_a_timeout(workflow):
    text = (WORKFLOWS / workflow).read_text()
    mode, id_var = SCHEDULED[workflow]
    assert f"uv run python ckai_bot.py {mode}\n" in text
    assert f"{id_var}: ${{{{ vars.{id_var} }}}}" in text
    if workflow != "run_bot_on_metaculus_cup.yaml":  # the Cup re-forecasts every open question; no short cap
        assert "timeout-minutes: 40" in text
    # Each workflow is its own concurrency group (the group is the workflow's name).
    assert "group: ${{ github.workflow }}" in text


def test_forecasting_workflows_have_distinct_names():
    names = [
        next(line for line in (WORKFLOWS / w).read_text().splitlines() if line.startswith("name:"))
        for w in BOT_WORKFLOWS
    ]
    assert len(set(names)) == len(names)


@pytest.mark.parametrize("workflow", ["run_bot_on_tournament.yaml", "run_bot_on_minibench.yaml"])
def test_tournament_schedule_line_runs_every_five_minutes(workflow):
    """The schedule (commented out until the season, or live) is the 5-minute one:
    questions are open 1.5 to 3 hours and GitHub drops many scheduled runs."""
    crons = [line for line in (WORKFLOWS / workflow).read_text().splitlines() if "cron:" in line]
    assert len(crons) == 1
    assert '-59/5 * * * *"' in crons[0]
