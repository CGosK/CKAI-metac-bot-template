"""Offline tests for the bot-benchmarking dry run (--mode benchmark_questions; benchmarks/PLAN-benchmark-32979.md).

The mode forecasts only a pinned list of open questions in Metaculus's bot-benchmarking question list whose posts
are in no tournament and no competition series, and only as a dry run. No network, no model calls.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CLI = "claude-cli/claude-test-1"
SERIES = "bot-benchmarking-question-list"


@pytest.fixture(autouse=True)
def local_env(monkeypatch, tmp_path):
    import claude_cli_llm

    for var in ("CI", "GITHUB_ACTIONS", "WIKI_RESEARCH", "WIKI_HELPER_MODEL", "PREDICTIONS_PER_QUESTION", "DRY_RUN",
                "METACULUS_BENCHMARK_TOKEN"):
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


def question(qid=1, state="open", slugs=(SERIES,), kind="binary"):
    from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion
    from forecasting_tools.data_models.questions import QuestionState

    common = dict(
        question_text=f"Question {qid}?",
        page_url=f"https://www.metaculus.com/questions/{qid}/",
        id_of_question=qid,
        state=QuestionState(state) if state else None,
        tournament_slugs=list(slugs),
    )
    if kind == "multiple_choice":
        return MultipleChoiceQuestion(options=["A", "B"], **common)
    return BinaryQuestion(**common)


def pinned(tmp_path, ids):
    path = tmp_path / "ids.json"
    path.write_text(json.dumps({"questions": [{"post_id": 1000 + i, "question_id": i} for i in ids]}))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


# ---- the per-question check -------------------------------------------------


def test_pinned_open_question_in_the_series_is_allowed():
    import ckai_bot

    assert ckai_bot.benchmark_problem(question(qid=1), frozenset({1})) is None


@pytest.mark.parametrize(
    "q, why",
    [
        (dict(qid=2), "not in the pinned"),
        (dict(state="closed"), "not open"),
        (dict(state="resolved"), "not open"),
        (dict(state=None), "not open"),
        (dict(slugs=("acx-2026",)), "tournament"),
        (dict(slugs=()), "tournament"),
        (dict(slugs=(SERIES, "minibench-2026-01-19")), "competition series"),
        (dict(slugs=(SERIES, "fall-futureeval-2026")), "competition series"),
        (dict(slugs=(SERIES, "metaculus-cup-fall-2025")), "competition series"),
    ],
)
def test_refusals(q, why):
    import ckai_bot

    problem = ckai_bot.benchmark_problem(question(**q), frozenset({1}))
    assert problem is not None and why in problem


def test_conditional_questions_are_refused():
    import ckai_bot
    from forecasting_tools import ConditionalQuestion

    q = ConditionalQuestion.model_construct(id_of_question=1, tournament_slugs=[SERIES])
    assert "conditional" in ckai_bot.benchmark_problem(q, frozenset({1}))


# ---- the pinned list --------------------------------------------------------


def test_pinned_list_loads_only_with_its_hash(tmp_path):
    import ckai_bot

    path, sha = pinned(tmp_path, [5, 7])
    assert ckai_bot.load_benchmark_ids(path, sha) == frozenset({5, 7})
    with pytest.raises(ckai_bot.BenchmarkRefused, match="pinned SHA-256"):
        ckai_bot.load_benchmark_ids(path, "0" * 64)
    with pytest.raises(ckai_bot.BenchmarkRefused, match="can't be read"):
        ckai_bot.load_benchmark_ids(tmp_path / "missing.json", sha)


def test_the_shipped_pin_matches_the_frozen_list():
    import ckai_bot

    if not ckai_bot.BENCHMARK_IDS.exists():
        pytest.skip("the frozen id list is local (gitignored)")
    assert ckai_bot.load_benchmark_ids()  # raises if the pin and the file disagree


# ---- the bot's own check ----------------------------------------------------


@pytest.fixture
def bench_bot(monkeypatch):
    import ckai_bot
    from forecasting_tools.forecast_bots.forecast_bot import ForecastBot

    seen = []

    async def fake_forecast_questions(self, questions, *args, **kwargs):
        seen.extend(questions)
        return [SimpleNamespace(errors=[], minutes_taken=0.1, prediction=0.5) for _ in questions]

    monkeypatch.setattr(ForecastBot, "forecast_questions", fake_forecast_questions)
    bot = ckai_bot.build_bot(publish=False, forecaster_models=[CLI])
    bot.benchmark_ids = frozenset({1, 2})
    return bot, seen


def test_bot_forecasts_pinned_questions(bench_bot):
    bot, seen = bench_bot
    qs = [question(qid=1), question(qid=2, kind="multiple_choice")]
    assert len(asyncio.run(bot.forecast_questions(qs, return_exceptions=True))) == 2
    assert seen == qs


@pytest.mark.parametrize("bad", [dict(qid=3), dict(state="closed"), dict(slugs=("acx-2026",))])
def test_bot_refuses_the_whole_batch_if_one_question_is_not_allowed(bench_bot, bad):
    import ckai_bot

    bot, seen = bench_bot
    with pytest.raises(ckai_bot.BenchmarkRefused):
        asyncio.run(bot.forecast_questions([question(qid=1), question(**bad)], return_exceptions=True))
    assert seen == []


def test_bot_refuses_when_publishing(bench_bot):
    import ckai_bot

    bot, seen = bench_bot
    bot.publish_reports_to_metaculus = True
    with pytest.raises((ckai_bot.BenchmarkRefused, ckai_bot.ClaudeCliRefused)):
        asyncio.run(bot.forecast_questions([question(qid=1)], return_exceptions=True))
    assert seen == []


def test_benchmark_check_alone_refuses_publishing_without_claude_cli(bench_bot):
    """The benchmark's own check, not the claude-cli one, refuses a publishing bot."""
    import ckai_bot

    bot, seen = bench_bot
    bot._claude_cli = False
    bot.publish_reports_to_metaculus = True
    with pytest.raises(ckai_bot.BenchmarkRefused):
        asyncio.run(bot.forecast_questions([question(qid=1)], return_exceptions=True))
    assert seen == []


def test_without_the_mode_a_claude_cli_bot_still_refuses_benchmark_questions(bench_bot):
    import ckai_bot

    bot, seen = bench_bot
    bot.benchmark_ids = None
    with pytest.raises(ckai_bot.ClaudeCliRefused):
        asyncio.run(bot.forecast_questions([question(qid=1)], return_exceptions=True))
    assert seen == []


def test_claude_cli_config_allows_the_mode_only_as_a_dry_run():
    import ckai_bot

    ckai_bot.check_claude_cli_config("benchmark_questions", publish=False)
    with pytest.raises(ckai_bot.ClaudeCliRefused):
        ckai_bot.check_claude_cli_config("benchmark_questions", publish=True)


# ---- fetch, run and results -------------------------------------------------


class FakeClient:
    def __init__(self, questions):
        self.questions = questions
        self.filters = []

    async def get_questions_matching_filter(self, api_filter, num_questions=None, error_if_question_target_missed=True):
        self.filters.append(api_filter)
        return self.questions


def test_fetch_asks_for_open_questions_in_the_project_and_rechecks_each():
    import ckai_bot

    good = question(qid=1)
    client = FakeClient([question(qid=9), good, question(qid=2, slugs=("acx-2026",))])
    assert ckai_bot.fetch_benchmark_questions(client, frozenset({1, 2})) == [good]
    (f,) = client.filters
    assert f.allowed_tournaments == [ckai_bot.BENCHMARK_PROJECT] and f.allowed_statuses == ["open"]


def test_run_sets_the_bot_up_and_writes_full_results(bench_bot, tmp_path, monkeypatch):
    import ckai_bot

    bot, seen = bench_bot
    path, sha = pinned(tmp_path, [1])
    monkeypatch.setattr(ckai_bot, "BENCHMARK_IDS", path)
    monkeypatch.setattr(ckai_bot, "BENCHMARK_IDS_SHA256", sha)
    out = tmp_path / "res" / "results.jsonl"
    reports = ckai_bot._run(bot, FakeClient([question(qid=1)]), "benchmark_questions", None, None, None, out)
    assert len(reports) == 1 and bot.benchmark_ids == frozenset({1})
    assert bot.skip_previously_forecasted_questions is False
    (row,) = [json.loads(line) for line in out.read_text().splitlines()]
    assert row["question_id"] == 1 and row["forecast"] == {"p": 0.5} and row["lost"] is False


def test_run_refuses_when_publishing(bench_bot):
    import ckai_bot

    bot, _ = bench_bot
    bot.publish_reports_to_metaculus = True
    with pytest.raises(ckai_bot.BenchmarkRefused):
        ckai_bot._run(bot, FakeClient([]), "benchmark_questions", None, None)


def test_forecast_fields_keep_full_numeric_and_mc_forecasts():
    import ckai_bot
    from forecasting_tools.data_models.multiple_choice_report import PredictedOption, PredictedOptionList
    from forecasting_tools.data_models.numeric_report import NumericDistribution, Percentile

    mc = PredictedOptionList(predicted_options=[PredictedOption(option_name="A", probability=0.3),
                                                PredictedOption(option_name="B", probability=0.7)])
    assert ckai_bot.forecast_fields(mc) == {"probs": {"A": 0.3, "B": 0.7}}
    dist = NumericDistribution(
        declared_percentiles=[Percentile(percentile=p, value=v) for p, v in
                              [(0.1, 10), (0.2, 20), (0.4, 40), (0.6, 60), (0.8, 80), (0.9, 90)]],
        open_upper_bound=True, open_lower_bound=True, upper_bound=100, lower_bound=0, zero_point=None,
        cdf_size=201)
    fields = ckai_bot.forecast_fields(dist)
    assert len(fields["cdf"]) == 201 and fields["percentiles"][0] == [0.1, 10.0]


# ---- command line -----------------------------------------------------------


@pytest.mark.parametrize(
    "argv, env, message",
    [
        (["--mode", "benchmark_questions", "--results", "x.jsonl"], {}, "dry run only"),
        (["--mode", "benchmark_questions", "--dry-run"], {}, "needs --results"),
        (["--mode", "benchmark_questions", "--dry-run", "--results", "x.jsonl"],
         {"METACULUS_BENCHMARK_TOKEN": "t", "METACULUS_TOKEN": "t"}, "reads with its own token"),
        (["--mode", "benchmark_questions", "--dry-run", "--per-type", "2", "--results", "x.jsonl"], {},
         "need --mode closed_questions"),
        (["--mode", "benchmark_questions", "--dry-run", "--results", "x.jsonl"],
         {"FORECASTER_MODELS": "openrouter/some-model", "SUMMARIZER_MODEL": "", "PARSER_MODEL": ""},
         "claude-cli models only"),
        (["--mode", "benchmark_questions", "--dry-run", "--results", "x.jsonl"],
         {"RESEARCHER_MODEL": "asknews/news-summaries"}, "no AskNews spend"),
    ],
)
def test_command_line_refusals(monkeypatch, capsys, argv, env, message):
    import ckai_bot

    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(sys, "argv", ["ckai_bot.py", *argv])
    with pytest.raises(SystemExit):
        ckai_bot.main()
    assert message in capsys.readouterr().err


def test_command_line_refuses_existing_results_and_a_bad_pin(monkeypatch, capsys, tmp_path):
    import ckai_bot

    existing = tmp_path / "r.jsonl"
    existing.write_text("")
    monkeypatch.setattr(sys, "argv", ["ckai_bot.py", "--mode", "benchmark_questions", "--dry-run",
                                      "--results", str(existing)])
    with pytest.raises(SystemExit):
        ckai_bot.main()
    assert "never overwritten" in capsys.readouterr().err
    path, _ = pinned(tmp_path, [1])
    monkeypatch.setattr(ckai_bot, "BENCHMARK_IDS", path)
    monkeypatch.setattr(sys, "argv", ["ckai_bot.py", "--mode", "benchmark_questions", "--dry-run",
                                      "--results", str(tmp_path / "new.jsonl")])
    with pytest.raises(SystemExit):
        ckai_bot.main()
    assert "pinned SHA-256" in capsys.readouterr().err


def test_results_keep_other_rows_when_one_forecast_fails(tmp_path):
    import ckai_bot

    class Bad:
        def get_cdf(self):
            raise ValueError("bad")

    from forecasting_tools.data_models.numeric_report import NumericDistribution

    bad = NumericDistribution.model_construct()
    out = tmp_path / "r.jsonl"
    reports = [SimpleNamespace(errors=[], minutes_taken=0.1, prediction=bad),
               SimpleNamespace(errors=[], minutes_taken=0.1, prediction=0.4)]
    ckai_bot.write_benchmark_results(out, [question(qid=1), question(qid=2)], reports)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert "forecast_error" in rows[0] and rows[1]["forecast"] == {"p": 0.4}


def test_library_gives_a_tournament_post_only_its_tournament_slug():
    """From API JSON: a post with a tournament and the series is refused; one with the series alone is allowed."""
    import ckai_bot
    from forecasting_tools import BinaryQuestion

    def api_post(projects):
        return {
            "id": 500, "title": "T?", "projects": projects, "status": "open", "open_time": "2026-01-01T00:00:00Z",
            "scheduled_close_time": "2027-01-01T00:00:00Z", "scheduled_resolve_time": "2027-01-02T00:00:00Z",
            "question": {"id": 1, "type": "binary", "title": "T?", "status": "open", "description": "",
                         "resolution_criteria": "", "fine_print": "", "my_forecasts": {"history": []},
                         "open_time": "2026-01-01T00:00:00Z", "scheduled_close_time": "2027-01-01T00:00:00Z",
                         "scheduled_resolve_time": "2027-01-02T00:00:00Z", "aggregations": {}},
        }

    series = {"question_series": [{"id": 32979, "slug": SERIES}],
              "default_project": {"id": 144, "type": "site_main", "slug": None, "name": "Metaculus Community"}}
    with_tournament = dict(series, tournament=[{"id": 1, "slug": "acx-2026"}])
    allowed = BinaryQuestion.from_metaculus_api_json(api_post(series))
    refused = BinaryQuestion.from_metaculus_api_json(api_post(with_tournament))
    assert refused.tournament_slugs == ["acx-2026"]
    assert ckai_bot.benchmark_problem(refused, frozenset({1})) is not None
    assert ckai_bot.benchmark_problem(allowed, frozenset({1})) is None
