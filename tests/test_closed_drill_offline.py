"""Offline tests for the closed-question drill (--mode closed_questions).

The drill forecasts only questions whose forecasting window has closed and whose
resolution is still due, in a fixed list of past and current tournaments, and
only as a dry run. These tests check each refusal and the helpers; no network,
no model calls.
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CLI = "claude-cli/claude-test-1"
FALL = "fall-futureeval-2026"
NOW = datetime.now(timezone.utc)


@pytest.fixture(autouse=True)
def local_env(monkeypatch, tmp_path):
    import claude_cli_llm

    for var in ("CI", "GITHUB_ACTIONS", "WIKI_RESEARCH", "WIKI_HELPER_MODEL", "PREDICTIONS_PER_QUESTION", "DRY_RUN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CKAI_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("RKIT_CLAUDE_BIN", str(tmp_path / "no-claude-here"))
    monkeypatch.setenv("FORECASTER_MODELS", CLI)
    monkeypatch.setenv("RESEARCHER_MODEL", "no_research")
    monkeypatch.setenv("SUMMARIZER_MODEL", CLI)
    monkeypatch.setenv("PARSER_MODEL", CLI)
    claude_cli_llm.reset_backend()
    yield
    claude_cli_llm.reset_backend()


def question(state="closed", due_days=10, slugs=(FALL,), qid=1, kind="binary", naive=False):
    from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion
    from forecasting_tools.data_models.questions import QuestionState

    due = None if due_days is None else NOW + timedelta(days=due_days)
    if due is not None and naive:
        due = due.replace(tzinfo=None)
    common = dict(
        question_text=f"Question {qid}?",
        page_url=f"https://www.metaculus.com/questions/{qid}/",
        id_of_question=qid,
        state=QuestionState(state) if state else None,
        scheduled_resolution_time=due,
        tournament_slugs=list(slugs),
    )
    if kind == "multiple_choice":
        return MultipleChoiceQuestion(options=["A", "B"], **common)
    return BinaryQuestion(**common)


# ---- the per-question check -------------------------------------------------


def test_closed_question_due_later_in_the_drill_is_allowed():
    import ckai_bot

    assert ckai_bot.closed_drill_problem(question(), {FALL}, NOW) is None
    assert ckai_bot.closed_drill_problem(question(naive=True), {FALL}, NOW) is None


@pytest.mark.parametrize("state", ["open", "upcoming", "resolved", None])
def test_any_state_but_closed_is_refused(state):
    import ckai_bot

    assert "not closed" in ckai_bot.closed_drill_problem(question(state=state), {FALL}, NOW)


@pytest.mark.parametrize("due_days", [-1, 0, None])
def test_resolution_due_now_past_or_unknown_is_refused(due_days):
    import ckai_bot

    q = question(due_days=due_days)
    now = NOW + timedelta(seconds=1) if due_days == 0 else NOW
    assert "not in the future" in ckai_bot.closed_drill_problem(q, {FALL}, now)


@pytest.mark.parametrize("slugs", [("bot-testing-area",), ("minibench",), ()])
def test_question_outside_the_drill_tournaments_is_refused(slugs):
    import ckai_bot

    assert "tournaments" in ckai_bot.closed_drill_problem(question(slugs=slugs), {FALL}, NOW)


# ---- the tournament allowlist ----------------------------------------------


def test_allowlist_is_fixed_past_and_current_seasons():
    import ckai_bot

    assert ckai_bot.CLOSED_DRILL_TOURNAMENTS == {
        "spring-aib-2026": 32916,
        "summer-futureeval-2026": 33022,
        FALL: 33121,
    }
    ckai_bot.check_drill_slugs([FALL, "spring-aib-2026"])


@pytest.mark.parametrize("slugs", [[], ["minibench"], ["bot-testing-area"], [FALL, "spring-futureeval-2027"], [33121]])
def test_slugs_off_the_allowlist_are_refused(slugs):
    import ckai_bot

    with pytest.raises(ckai_bot.DrillRefused):
        ckai_bot.check_drill_slugs(slugs)


# ---- claude-cli configuration ----------------------------------------------


def test_claude_cli_config_allows_the_drill_only_as_a_dry_run():
    import ckai_bot

    ckai_bot.check_claude_cli_config("closed_questions", publish=False)
    with pytest.raises(ckai_bot.ClaudeCliRefused, match="dry runs only"):
        ckai_bot.check_claude_cli_config("closed_questions", publish=True)
    for mode in ("tournament", "metaculus_cup"):
        with pytest.raises(ckai_bot.ClaudeCliRefused, match="closed questions"):
            ckai_bot.check_claude_cli_config(mode, publish=False)


# ---- the bot's check before forecasting ------------------------------------


@pytest.fixture
def drill_bot(monkeypatch):
    """A claude-cli bot set up for the drill, whose library forecasting step is
    replaced by a recorder, so a question that passes the checks costs nothing."""
    import ckai_bot
    from forecasting_tools.forecast_bots.forecast_bot import ForecastBot

    seen = []

    async def fake_forecast_questions(self, questions, *args, **kwargs):
        seen.extend(questions)
        return [SimpleNamespace(errors=[], minutes_taken=0.1, prediction=0.5) for _ in questions]

    monkeypatch.setattr(ForecastBot, "forecast_questions", fake_forecast_questions)
    bot = ckai_bot.build_bot(publish=False, forecaster_models=[CLI])
    bot.closed_drill_slugs = frozenset({FALL})
    return bot, seen


def test_bot_forecasts_allowed_closed_questions(drill_bot):
    bot, seen = drill_bot
    qs = [question(qid=1), question(qid=2, kind="multiple_choice")]
    assert len(asyncio.run(bot.forecast_questions(qs, return_exceptions=True))) == 2
    assert seen == qs


@pytest.mark.parametrize(
    "bad",
    [
        dict(state="open"),
        dict(state="resolved"),
        dict(due_days=-2),
        dict(slugs=("bot-testing-area",)),
    ],
)
def test_bot_refuses_the_whole_batch_if_one_question_is_not_allowed(drill_bot, bad):
    import ckai_bot

    bot, seen = drill_bot
    qs = [question(qid=1), question(qid=2, **bad)]
    with pytest.raises(ckai_bot.DrillRefused, match="questions/2/"):
        asyncio.run(bot.forecast_questions(qs, return_exceptions=True))
    assert seen == []


def test_bot_refuses_the_drill_when_publishing(drill_bot):
    import ckai_bot

    bot, seen = drill_bot
    bot.publish_reports_to_metaculus = True
    with pytest.raises((ckai_bot.DrillRefused, ckai_bot.ClaudeCliRefused), match="publishing is on"):
        asyncio.run(bot.forecast_questions([question()], return_exceptions=True))
    assert seen == []


def test_bot_refuses_the_drill_when_publishing_without_claude_cli(monkeypatch, drill_bot):
    import ckai_bot

    bot, seen = drill_bot
    bot._claude_cli = False  # an API-key bot: the drill's own check must still refuse
    bot.publish_reports_to_metaculus = True
    with pytest.raises(ckai_bot.DrillRefused, match="publishing is on"):
        asyncio.run(bot.forecast_questions([question()], return_exceptions=True))
    assert seen == []


def test_bot_refuses_a_drill_set_to_a_tournament_off_the_allowlist(drill_bot):
    import ckai_bot

    bot, seen = drill_bot
    bot.closed_drill_slugs = frozenset({"minibench"})
    with pytest.raises(ckai_bot.DrillRefused, match="Not allowed: minibench"):
        asyncio.run(bot.forecast_questions([question(slugs=("minibench",))], return_exceptions=True))
    assert seen == []


def test_without_the_drill_a_claude_cli_bot_still_refuses_closed_tournament_questions(drill_bot):
    import ckai_bot

    bot, seen = drill_bot
    bot.closed_drill_slugs = None
    with pytest.raises(ckai_bot.ClaudeCliRefused, match="bot-testing area"):
        asyncio.run(bot.forecast_questions([question()], return_exceptions=True))
    assert seen == []


# ---- fetching, sampling, results -------------------------------------------


class FakeClient:
    def __init__(self, questions):
        self.questions = questions
        self.filters = []

    async def get_questions_matching_filter(self, api_filter, num_questions=None, error_if_question_target_missed=True):
        self.filters.append((api_filter, num_questions, error_if_question_target_missed))
        return self.questions


def test_fetch_asks_for_closed_questions_due_later_and_rechecks_each():
    import ckai_bot

    good = question(qid=1)
    client = FakeClient([good, question(qid=2, state="open"), question(qid=3, due_days=-1)])
    assert ckai_bot.fetch_closed_drill_questions(client, (FALL, "spring-aib-2026")) == [good]
    api_filter, num, strict = client.filters[0]
    assert api_filter.allowed_statuses == ["closed"]
    assert api_filter.allowed_tournaments == [33121, 32916]
    assert api_filter.scheduled_resolve_time_gt is not None
    assert num >= 1000 and strict is False


def test_fetch_refuses_slugs_off_the_allowlist_before_asking():
    import ckai_bot

    client = FakeClient([question()])
    with pytest.raises(ckai_bot.DrillRefused):
        ckai_bot.fetch_closed_drill_questions(client, ("minibench",))
    assert client.filters == []


def test_sample_per_type_is_seeded_capped_and_stable():
    import ckai_bot

    qs = [question(qid=i) for i in range(1, 11)] + [question(qid=i, kind="multiple_choice") for i in range(11, 14)]
    every = ckai_bot.sample_per_type(qs, None, 0)
    assert [q.id_of_question for q in every] == list(range(1, 11)) + [11, 12, 13]
    a = ckai_bot.sample_per_type(list(reversed(qs)), 4, 7)
    b = ckai_bot.sample_per_type(qs, 4, 7)
    assert [q.id_of_question for q in a] == [q.id_of_question for q in b]
    kinds = [type(q).__name__ for q in a]
    assert kinds.count("BinaryQuestion") == 4 and kinds.count("MultipleChoiceQuestion") == 3
    ids = [q.id_of_question for q in a if type(q).__name__ == "BinaryQuestion"]
    assert ids == sorted(ids)


def test_results_file_has_one_line_per_question(tmp_path):
    import ckai_bot

    qs = [question(qid=1), question(qid=2)]
    ok = SimpleNamespace(errors=["one prediction failed"], minutes_taken=1.5, prediction=0.3)
    path = tmp_path / "out" / "results.jsonl"
    ckai_bot.write_drill_results(path, qs, [ok, ValueError("Guard G2: units mismatch suspected")])
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0] == {
        "url": qs[0].page_url,
        "question_id": 1,
        "type": "BinaryQuestion",
        "lost": False,
        "errors": ["one prediction failed"],
        "minutes": 1.5,
        "prediction": "0.3",
    }
    assert rows[1]["lost"] is True and rows[1]["error"].startswith("ValueError: Guard G2")


def test_run_drill_sets_the_bot_up_and_writes_results(drill_bot, tmp_path):
    import ckai_bot

    bot, seen = drill_bot
    bot.closed_drill_slugs = None
    client = FakeClient([question(qid=1), question(qid=2, kind="multiple_choice")])
    out = tmp_path / "results.jsonl"
    drill = ckai_bot.DrillOptions((FALL,), None, 0, out)
    bot.skip_previously_forecasted_questions = True
    reports = ckai_bot._run(bot, client, "closed_questions", None, drill)
    assert len(reports) == 2
    assert bot.closed_drill_slugs == frozenset({FALL})
    assert bot.skip_previously_forecasted_questions is False
    assert [q.id_of_question for q in seen] == [1, 2]
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["question_id"], r["lost"]) for r in rows] == [(1, False), (2, False)]


def test_run_drill_without_options_is_refused(drill_bot):
    import ckai_bot

    bot, _ = drill_bot
    with pytest.raises(ckai_bot.DrillRefused):
        ckai_bot._run(bot, FakeClient([]), "closed_questions", None, None)


# ---- command line ----------------------------------------------------------


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--mode", "closed_questions", "--tournaments", FALL], "dry run only"),
        (["--mode", "closed_questions", "--dry-run"], "None given"),
        (["--mode", "closed_questions", "--dry-run", "--tournaments", "minibench"], "Not allowed: minibench"),
        (["--mode", "closed_questions", "--dry-run", "--tournaments", FALL, "--per-type", "0"], "at least 1"),
        (["--mode", "test_questions", "--dry-run", "--tournaments", FALL], "need --mode closed_questions"),
        (["--mode", "tournament", "--dry-run", "--per-type", "3"], "need --mode closed_questions"),
        (["--mode", "test_questions", "--dry-run", "--results", "x.jsonl"], "need --mode closed_questions"),
    ],
)
def test_command_line_refusals(monkeypatch, capsys, argv, message):
    import ckai_bot

    monkeypatch.setattr(sys, "argv", ["ckai_bot.py", *argv])
    with pytest.raises(SystemExit):
        ckai_bot.main()
    assert message in capsys.readouterr().err


# ---- drill summary and shape replay (backtest/, no model calls) -------------


def test_drill_summary_counts_outcomes_and_guard_events(monkeypatch, tmp_path):
    from backtest import drill

    monkeypatch.setattr(drill, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(drill, "OUT", tmp_path / "out")
    folder = tmp_path / "runs" / "d"
    folder.mkdir(parents=True)
    u = "https://www.metaculus.com/questions/{}"
    rows = [
        {"url": u.format(1), "question_id": 1, "type": "MultipleChoiceQuestion", "lost": False, "errors": [],
         "minutes": 2.0, "prediction": "x"},
        {"url": u.format(2), "question_id": 2, "type": "NumericQuestion", "lost": True,
         "error": "ValueError: Guard G2: units mismatch suspected"},
        {"url": u.format(3), "question_id": 3, "type": "NumericQuestion", "lost": False, "errors": ["a", "b"],
         "minutes": 3.0, "prediction": "y"},
    ]
    (folder / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "run.log").write_text("\n".join([
        f"W - Guard G1: {u.format(1)}: Parsed option 'Z' matches none; re-parsing.",
        f"W - Guard G1: option probabilities for {u.format(1)} summed to 0.950; rescaled to 1.",
        f"W - Guard G2: units mismatch suspected for {u.format(2)}: 3 of 6; re-parsing.",
        f"W - Guard G2: units mismatch suspected for {u.format(3)}: 3 of 6; re-parsing.",
        f"W - Guard G2: the re-parse for {u.format(3)} fixed the units.",
        "W - Usage guard pause: waiting 10 min before the next call.",
        # the same error text again in the library's later summaries: not new flags
        f"W - Encountered errors while predicting: ['Guard G2: units mismatch suspected for {u.format(2)}: 3 of 6']",
        f"I - Errors: ['Guard G2: units mismatch suspected for {u.format(2)}: 3 of 6']",
        f"x Guard G1: {u.format(1)}: Parsed option 'Z' matches none",
    ]))
    report = drill.summary("d")
    assert report["by_type"]["NumericQuestion"] == {
        "questions": 2, "lost": 1, "published (dry run)": 1, "with failed predictions": 1,
        "failed predictions": 2, "minutes": 3.0, "predictions dropped by G2 after re-parse": 1,
    }
    assert report["guard_and_research_events"]["MultipleChoiceQuestion"] == {"G1 re-parse": 1, "G1 rescaled": 1}
    assert report["guard_and_research_events"]["NumericQuestion"] == {"G2 flag": 2, "G2 fixed by re-parse": 1}
    assert report["log_counts"]["usage guard pauses"] == 1
    assert (tmp_path / "out" / "d-summary.json").exists()


def test_drill_launch_never_overwrites(monkeypatch, tmp_path):
    from backtest import drill

    monkeypatch.setattr(drill, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(drill.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="x"))
    monkeypatch.setenv("FORECASTER_MODELS", CLI)
    path = drill.launch("d", "cmd")
    assert f"FORECASTER_MODELS: {CLI}" in path.read_text()
    with pytest.raises(SystemExit, match="never overwritten"):
        drill.launch("d", "cmd")


def test_replay_formats_slips_and_mc_expectations():
    from backtest import replay_shapes as rs
    from forecasting_tools import NumericQuestion

    pp = NumericQuestion(question_text="Change?", page_url="u", upper_bound=15, lower_bound=-15,
                         open_upper_bound=True, open_lower_bound=True, unit_of_measure="pp", zero_point=None)
    rows = rs.formats([-4.0, 6.0], pp)
    assert rows["percent"] == [("-4%", -4.0, -0.04), ("6%", 6.0, 0.06)]
    assert "magnitude word" not in rows  # values under 1,000
    millions = NumericQuestion(question_text="Sales?", page_url="u", upper_bound=100, lower_bound=70,
                               open_upper_bound=True, open_lower_bound=False, unit_of_measure="US $m",
                               zero_point=None)
    words = rs.formats([91.0], millions)["magnitude word"]
    assert words == [("91 million", 91.0, 91.0)]  # the unit carries the magnitude: not a slip
    variants = {label: expect for label, _, expect in rs.mc_variants(["Option 1", "Other"])}
    assert variants["Option X: prefix"] == "raise"  # a real name starts with "option": no stripping
    assert variants["sum 0.98"] == "rescaled" and variants["sum 1.12"] == "raise"


def test_drill_refuses_conditional_questions():
    import ckai_bot
    from forecasting_tools import ConditionalQuestion

    branch = question(state="open", qid=9)
    conditional = ConditionalQuestion(
        question_text="If A, then B?", page_url="https://www.metaculus.com/questions/8/", id_of_question=8,
        state=question().state, scheduled_resolution_time=NOW + timedelta(days=5), tournament_slugs=[FALL],
        parent=question(qid=6), child=question(qid=7), question_yes=branch, question_no=branch,
    )
    assert "conditional" in ckai_bot.closed_drill_problem(conditional, {FALL}, NOW)


def test_as_utc_treats_naive_times_as_utc():
    import ckai_bot

    naive = datetime(2026, 12, 1, 12, 0)
    assert ckai_bot._as_utc(naive) == datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    assert ckai_bot._as_utc(None) is None


def test_command_line_refuses_an_existing_results_file(monkeypatch, capsys, tmp_path):
    import ckai_bot

    existing = tmp_path / "results.jsonl"
    existing.write_text("{}\n")
    monkeypatch.setattr(sys, "argv", ["ckai_bot.py", "--mode", "closed_questions", "--dry-run", "--tournaments",
                                      FALL, "--results", str(existing)])
    with pytest.raises(SystemExit):
        ckai_bot.main()
    assert "never overwritten" in capsys.readouterr().err
    assert existing.read_text() == "{}\n"


def test_drill_launch_reads_settings_from_dotenv(monkeypatch, tmp_path):
    from backtest import drill

    monkeypatch.setattr(drill, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(drill, "ROOT", tmp_path)
    monkeypatch.setattr(drill.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="x"))
    monkeypatch.delenv("FORECASTER_MODELS", raising=False)
    (tmp_path / ".env").write_text("FORECASTER_MODELS=claude-cli/from-dotenv\n")
    text = drill.launch("d", "cmd").read_text()
    assert "FORECASTER_MODELS: claude-cli/from-dotenv" in text


def test_replay_percent_ground_truth_follows_the_unit():
    from backtest import replay_shapes as rs
    from forecasting_tools import NumericQuestion

    def q(lo, hi, unit):
        return NumericQuestion(question_text="?", page_url="u", upper_bound=hi, lower_bound=lo,
                               open_upper_bound=True, open_lower_bound=True, unit_of_measure=unit, zero_point=None)

    assert rs.formats([0.3], q(-1, 1, "%"))["percent"] == [("0.3%", 0.3, 0.003)]
    assert rs.formats([0.3], q(-1, 1, None))["percent of a fraction"] == [("30%", 0.3, 30.0)]
    seats = rs.formats([6.0], q(-15, 15, "seats"))
    assert "percent" not in seats and "percent of a fraction" not in seats


def test_drill_summary_counts_drops_inside_a_lost_questions_nested_error(monkeypatch, tmp_path):
    from backtest import drill

    monkeypatch.setattr(drill, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(drill, "OUT", tmp_path / "out")
    folder = tmp_path / "runs" / "d"
    folder.mkdir(parents=True)
    nested = ("RuntimeError: Expected at least 1.5 successful predictions, but only got 0. Errors encountered: "
              "['Guard G2: units mismatch suspected for u: x', 'Guard G2: units mismatch suspected for u: y', "
              "'Guard G1: still failing after the re-parse for u: z']")
    rows = [{"url": "https://www.metaculus.com/questions/5", "question_id": 5, "type": "NumericQuestion",
             "lost": True, "error": nested}]
    (folder / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = drill.summary("d")
    t = report["by_type"]["NumericQuestion"]
    assert t["predictions dropped by G2 after re-parse"] == 2
    assert t["predictions dropped by G1 after re-parse"] == 1
