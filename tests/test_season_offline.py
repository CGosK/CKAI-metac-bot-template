"""
Season operations (PLAN-january-setup v2, R1 to R5): one event loop per process,
tournament id overrides, one-tournament run modes, the
coverage alarm, and the credit guard. No network, no model calls.

Run with:  uv run --with pytest python -m pytest tests -q
"""

from __future__ import annotations

import asyncio
import inspect
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODELS = ["openrouter/test/model-a", "openrouter/test/model-b"]
NOW = datetime(2027, 1, 12, 18, 0, tzinfo=timezone.utc)
ID_VARS = ("AI_COMPETITION_ID", "MINIBENCH_ID", "METACULUS_CUP_ID")


@pytest.fixture(autouse=True)
def offline_env(monkeypatch):
    monkeypatch.setenv("FORECASTER_MODELS", ",".join(MODELS))
    monkeypatch.setenv("RESEARCHER_MODEL", "no_research")
    monkeypatch.setenv("SUMMARIZER_MODEL", "openrouter/test/summarizer")
    monkeypatch.setenv("PARSER_MODEL", "openrouter/test/parser")
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test-not-a-real-key")
    for var in (*ID_VARS, "CREDIT_FLOOR_USD", "REASONING_EFFORT", "WIKI_RESEARCH", "WIKI_HELPER_MODEL",
                "PROMPT_VERSION", "FORECASTER_MAX_TOKENS", "DRY_RUN"):
        monkeypatch.delenv(var, raising=False)
    yield


def _bot():
    import ckai_bot

    return ckai_bot.build_bot(publish=False, forecaster_models=MODELS)


# ---- one event loop per process -------------------------------------------------

def test_asyncio_run_reuses_one_event_loop():
    """main.py's research limiter is one class-level asyncio.Semaphore, which binds
    to the first event loop that waits on it. "tournament" mode calls asyncio.run
    twice; that is safe only because forecasting-tools applies nest_asyncio, which
    makes asyncio.run reuse one loop. If a library update drops it, this fails and
    the limiter needs a per-loop override."""
    import ckai_bot  # noqa: F401  (imports forecasting_tools, which patches asyncio.run)

    async def running_loop():
        return asyncio.get_running_loop()

    first = asyncio.run(running_loop())  # held, so a new loop can't reuse its address
    assert asyncio.run(running_loop()) is first


def test_template_research_uses_the_class_level_limiter():
    """The test above guards this limiter; if the template changes it, look again."""
    import main

    assert "async with self._concurrency_limiter:" in inspect.getsource(main.SpringTemplateBot2027.run_research)
    assert isinstance(main.SpringTemplateBot2027.__dict__["_concurrency_limiter"], asyncio.Semaphore)


# ---- R1: tournament ids ----------------------------------------------------------

def test_tournament_ids_default_to_this_season():
    import ckai_bot
    from forecasting_tools import MetaculusClient

    assert ckai_bot.tournament_id("futureeval") == MetaculusClient.CURRENT_AI_COMPETITION_ID == 33232
    assert ckai_bot.tournament_id("minibench") == MetaculusClient.CURRENT_MINIBENCH_ID
    assert ckai_bot.tournament_id("metaculus_cup") == MetaculusClient.CURRENT_METACULUS_CUP_ID


def test_tournament_id_overrides(monkeypatch):
    import ckai_bot

    monkeypatch.setenv("AI_COMPETITION_ID", " 34567 ")
    monkeypatch.setenv("MINIBENCH_ID", "minibench-2027")
    assert ckai_bot.tournament_id("futureeval") == 34567
    assert ckai_bot.tournament_id("minibench") == "minibench-2027"


@pytest.mark.parametrize("bad", ["Spring AIB", "-1", "spring_aib", "https://www.metaculus.com/x/", "12.5"])
def test_malformed_tournament_id_fails(monkeypatch, bad):
    import ckai_bot

    monkeypatch.setenv("AI_COMPETITION_ID", bad)
    with pytest.raises(ValueError, match="AI_COMPETITION_ID"):
        ckai_bot.tournament_id("futureeval")


def test_malformed_tournament_id_stops_the_run_before_anything(monkeypatch, capsys):
    import ckai_bot

    monkeypatch.setenv("MINIBENCH_ID", "Mini Bench")
    monkeypatch.setattr(sys, "argv", ["ckai_bot.py", "--mode", "minibench"])
    monkeypatch.setattr(ckai_bot, "build_bot", lambda *a, **k: pytest.fail("built a bot"))
    with pytest.raises(SystemExit, match="MINIBENCH_ID"):
        ckai_bot.main()


class _RecordingBot:
    def __init__(self):
        self.calls: list[tuple[object, int]] = []
        self.skip_previously_forecasted_questions = True
        self.loops: set[int] = set()

    async def forecast_on_tournament(self, tid, return_exceptions=False):
        self.calls.append(tid)
        self.loops.add(id(asyncio.get_running_loop()))
        return [f"report-{tid}"]


@pytest.mark.parametrize(
    "mode, expected",
    [("tournament", ["FE", "MB"]), ("futureeval", ["FE"]), ("minibench", ["MB"]), ("metaculus_cup", ["CUP"])],
)
def test_run_modes_forecast_their_tournaments(mode, expected):
    import ckai_bot

    bot = _RecordingBot()
    ids = {"futureeval": "FE", "minibench": "MB", "metaculus_cup": "CUP"}
    tournaments = {k: ids[k] for k in ckai_bot.TOURNAMENT_MODES[mode]}
    reports = ckai_bot._run(bot, None, mode, None, None, tournaments)
    assert bot.calls == expected
    assert reports == [f"report-{t}" for t in expected]
    assert bot.skip_previously_forecasted_questions is (mode != "metaculus_cup")


def test_run_uses_the_overrides_when_called_without_ids(monkeypatch):
    import ckai_bot

    monkeypatch.setenv("AI_COMPETITION_ID", "999")
    bot = _RecordingBot()
    ckai_bot._run(bot, None, "futureeval", None)
    assert bot.calls == [999]


@pytest.mark.parametrize("mode", ["futureeval", "minibench"])
def test_claude_cli_refuses_the_one_tournament_modes(monkeypatch, mode):
    import ckai_bot

    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    with pytest.raises(ckai_bot.ClaudeCliRefused):
        ckai_bot.check_claude_cli_config(mode, publish=False)


# ---- R4: coverage ------------------------------------------------------------------

def _q(url, opened_min_ago, closes_in_min, forecasted=False, naive=False, now=NOW):
    opened = now - timedelta(minutes=opened_min_ago)
    closes = now + timedelta(minutes=closes_in_min)
    if naive:
        opened, closes = opened.replace(tzinfo=None), closes.replace(tzinfo=None)
    return SimpleNamespace(page_url=url, open_time=opened, close_time=closes, already_forecasted=forecasted)


def test_coverage_misses():
    import ckai_bot

    questions = [
        _q("forecasted-late", 80, 10, forecasted=True),
        _q("old-unforecast", 50, 130),
        _q("young-unforecast", 10, 170),
        _q("young-closing-soon", 10, 20),
        _q("naive-times-old", 60, 120, naive=True),
        _q("just-under", 44, 46),
    ]
    missed = [q.page_url for q in ckai_bot.coverage_misses(questions, NOW)]
    assert missed == ["old-unforecast", "young-closing-soon", "naive-times-old"]


def test_coverage_misses_handles_missing_times():
    import ckai_bot

    q = SimpleNamespace(page_url="x", open_time=None, close_time=None, already_forecasted=False)
    assert ckai_bot.coverage_misses([q], NOW) == []


class _ListingClient:
    """Open questions by tournament id, and (for the heartbeat) the newest questions in any status."""

    def __init__(self, by_id, fail=(), newest=None, newest_fails=False):
        self.by_id, self.fail, self.asked = by_id, set(fail), []
        self.newest, self.newest_fails, self.newest_asked = newest or {}, newest_fails, []

    def get_all_open_questions_from_tournament(self, tid):
        self.asked.append(tid)
        if tid in self.fail:
            raise ConnectionError("listing down")
        return self.by_id.get(tid, [])

    async def get_questions_matching_filter(self, api_filter, *args, **kwargs):
        tid = api_filter.allowed_tournaments[0]
        self.newest_asked.append(tid)
        if self.newest_fails:
            raise ConnectionError("down")
        return self.newest.get(tid, [])


def test_check_coverage_lists_each_tournament_and_reports_misses(monkeypatch):
    import ckai_bot

    monkeypatch.setenv("AI_COMPETITION_ID", "111")
    monkeypatch.setenv("MINIBENCH_ID", "mb")
    client = _ListingClient({111: [_q("fe-miss", 60, 30)], "mb": [_q("mb-ok", 60, 30, forecasted=True)]})
    alarms = ckai_bot.check_coverage(client, ("futureeval", "minibench"), NOW)
    assert client.asked == [111, "mb"]
    assert len(alarms) == 1 and "fe-miss" in alarms[0] and "futureeval" in alarms[0]


def _opened(minutes_ago, open_for=90, now=NOW):
    opened = now - timedelta(minutes=minutes_ago)
    return SimpleNamespace(open_time=opened, close_time=opened + timedelta(minutes=open_for))


def test_heartbeat_flags_a_futureeval_id_with_no_new_question(monkeypatch):
    """A stale id (last season's) lists nothing open; without this the run would pass every time."""
    import ckai_bot

    monkeypatch.setenv("AI_COMPETITION_ID", "111")
    stale = _ListingClient({}, newest={111: [_opened(7 * 24 * 60), _opened(9 * 24 * 60)]})
    alarms = ckai_bot.check_coverage(stale, ("futureeval",), NOW)
    assert len(alarms) == 1 and "no new question for over 6 days" in alarms[0] and "AI_COMPETITION_ID" in alarms[0]

    fresh = _ListingClient({}, newest={111: [_opened(5 * 24 * 60)]})
    assert ckai_bot.check_coverage(fresh, ("futureeval",), NOW) == []

    # A season opens with a practice question weeks early: it closing recently is an event.
    practice = _ListingClient({}, newest={111: [_opened(21 * 24 * 60, open_for=21 * 24 * 60 - 60)]})
    assert ckai_bot.check_coverage(practice, ("futureeval",), NOW) == []

    # A question published but not yet open counts as fresh.
    upcoming = _ListingClient({}, newest={111: [_opened(-120), _opened(30 * 24 * 60)]})
    assert ckai_bot.check_coverage(upcoming, ("futureeval",), NOW) == []

    empty = _ListingClient({})
    assert "newest opened None" in ckai_bot.check_coverage(empty, ("futureeval",), NOW)[0]

    down = _ListingClient({}, newest_fails=True)
    assert "Couldn't read" in ckai_bot.check_coverage(down, ("futureeval",), NOW)[0]


def test_heartbeat_skips_minibench_and_tournaments_with_open_questions(monkeypatch):
    import ckai_bot

    monkeypatch.setenv("AI_COMPETITION_ID", "111")
    monkeypatch.setenv("MINIBENCH_ID", "mb")
    client = _ListingClient({111: [_q("open-done", 10, 80, forecasted=True)]})
    assert ckai_bot.check_coverage(client, ("futureeval", "minibench"), NOW) == []
    assert client.newest_asked == []  # FutureEval had an open question; MiniBench is never checked


def test_newest_question_time_reads_one_page_in_any_status():
    import ckai_bot

    client = _ListingClient({}, newest={7: [_opened(300, open_for=280), SimpleNamespace(open_time=None, close_time=None),
                                            _opened(90, open_for=180)]})
    # latest event: the first question's close, 20 minutes ago (the second hasn't closed yet)
    assert ckai_bot.newest_question_time(client, 7, NOW) == NOW - timedelta(minutes=20)
    assert client.newest_asked == [7]


def test_failed_listing_is_an_alarm(monkeypatch):
    import ckai_bot

    monkeypatch.setenv("AI_COMPETITION_ID", "111")
    alarms = ckai_bot.check_coverage(_ListingClient({}, fail={111}), ("futureeval",), NOW)
    assert len(alarms) == 1 and "couldn't list" in alarms[0]


# ---- R5: credit guard --------------------------------------------------------------

def test_credit_floor(monkeypatch, capsys):
    import ckai_bot

    assert ckai_bot.credit_floor() == ckai_bot.DEFAULT_CREDIT_FLOOR_USD
    monkeypatch.setenv("CREDIT_FLOOR_USD", "0")
    assert ckai_bot.credit_floor() == 0
    monkeypatch.setenv("CREDIT_FLOOR_USD", "12.5")
    assert ckai_bot.credit_floor() == 12.5
    capsys.readouterr()
    for bad in ("-1", "five", "nan", "inf", "$5", "5 USD"):
        monkeypatch.setenv("CREDIT_FLOOR_USD", bad)
        assert ckai_bot.credit_floor() == ckai_bot.DEFAULT_CREDIT_FLOOR_USD  # a typo never stops the bot
        assert "::error::CREDIT_FLOOR_USD must be" in capsys.readouterr().out


@pytest.mark.parametrize(
    "info, expected",
    [
        (dict(limit=None, limit_remaining=None, usage=3), "unknown"),
        ({}, "unknown"),
        ({"limit": 100, "limit_remaining": 4.99}, "stop"),
        ({"limit": 100, "limit_remaining": 19}, "warn"),
        ({"limit": 100, "limit_remaining": 20}, "ok"),
        ({"limit": None, "limit_remaining": 50}, "ok"),
    ],
)
def test_credit_status(info, expected):
    import ckai_bot

    status, message = ckai_bot.credit_status(info, floor=5.0)
    assert status == expected
    assert "$" not in message and not any(str(v) in message for v in info.values() if isinstance(v, float))


def test_annotations_are_escaped_and_capped(capsys):
    import ckai_bot

    ckai_bot.annotate("error", "503 Service\nUnavailable 100%\r")
    assert capsys.readouterr().out == "::error::503 Service%0AUnavailable 100%25%0D\n"
    ckai_bot.annotate_all("error", [f"miss {i}" for i in range(12)])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == ckai_bot.MAX_ANNOTATIONS + 1
    assert lines[-1] == f"::error::... and {12 - ckai_bot.MAX_ANNOTATIONS} more (see the log)"


def test_check_credit_never_stops_on_a_failed_read(monkeypatch):
    import ckai_bot

    def down(key):
        raise ConnectionError("no network")

    monkeypatch.setattr(ckai_bot, "fetch_openrouter_key_info", down)
    assert ckai_bot.check_credit(5.0)[0] == "unknown"
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert ckai_bot.check_credit(5.0)[0] == "unknown"


def test_check_credit_reads_the_key_once(monkeypatch):
    import ckai_bot

    seen = []
    monkeypatch.setattr(
        ckai_bot, "fetch_openrouter_key_info", lambda key: seen.append(key) or {"limit": 10, "limit_remaining": 1}
    )
    assert ckai_bot.check_credit(5.0)[0] == "stop"
    assert seen == ["offline-test-not-a-real-key"]


# ---- main(): credit stop, alarms fail the run after posting ------------------------

class _FakeBot(_RecordingBot):
    def __init__(self, failures=()):
        super().__init__()
        self.research_count = 2
        self.research_failures = list(failures)
        self.summary_logged = False

    def log_report_summary(self, reports):
        self.summary_logged = True


def _main(monkeypatch, *, credit=("ok", "fine"), bot=None, listing=None, dry_run=False):
    import ckai_bot

    monkeypatch.setattr(ckai_bot, "check_environment", lambda strict: None)
    monkeypatch.setattr(ckai_bot, "check_credit", lambda floor: credit)
    monkeypatch.setattr(ckai_bot, "print_run_summary_banner", lambda *a, **k: None)
    monkeypatch.setattr(ckai_bot, "build_bot", lambda publish, models: bot)
    client = _ListingClient(listing or {})
    fake_client_class = type(
        "FakeClient", (), {"__new__": lambda cls: client, "CURRENT_AI_COMPETITION_ID": 111,
                           "CURRENT_MINIBENCH_ID": "minibench", "CURRENT_METACULUS_CUP_ID": 222},
    )
    monkeypatch.setattr(ckai_bot, "MetaculusClient", fake_client_class)
    argv = ["ckai_bot.py", "--mode", "futureeval"] + (["--dry-run"] if dry_run else [])
    monkeypatch.setattr(sys, "argv", argv)
    ckai_bot.main()
    return client


def test_main_stops_before_forecasting_when_credit_is_below_the_floor(monkeypatch, capsys):
    with pytest.raises(SystemExit) as stop:
        _main(monkeypatch, credit=("stop", "below floor"), bot=None)
    assert stop.value.code == 1
    assert "::error::below floor" in capsys.readouterr().out


@pytest.mark.parametrize("dry_run, shown", [(False, True), (True, False)])
def test_unknown_credit_is_a_warning_when_publishing(monkeypatch, capsys, dry_run, shown):
    bot = _FakeBot()
    _main(monkeypatch, credit=("unknown", "no limit on the key"), bot=bot, dry_run=dry_run,
          listing={111: [_q("done", 60, 30, forecasted=True)]})
    assert ("::warning::no limit on the key" in capsys.readouterr().out) is shown


def test_main_clean_run_exits_normally(monkeypatch):
    bot = _FakeBot()
    client = _main(monkeypatch, bot=bot, listing={111: [_q("done", 60, 30, forecasted=True)]})
    assert bot.calls == [111] and bot.summary_logged and client.asked == [111]


def test_main_coverage_miss_fails_the_run_after_the_summary(monkeypatch, capsys):
    bot = _FakeBot()
    with pytest.raises(SystemExit) as stop:
        _main(monkeypatch, bot=bot, listing={111: [_q("missed", 60, 30, now=datetime.now(timezone.utc))]})
    assert stop.value.code == 1 and bot.summary_logged
    assert "::error::No forecast on futureeval question missed" in capsys.readouterr().out


def test_main_research_failure_fails_the_run(monkeypatch, capsys):
    bot = _FakeBot(failures=["https://example.test/q/1 (RuntimeError)"])
    with pytest.raises(SystemExit) as stop:
        _main(monkeypatch, bot=bot, listing={111: [_q("done", 60, 30, forecasted=True)]})
    assert stop.value.code == 1
    assert "::error::Research failed" in capsys.readouterr().out


def test_alarms_print_before_a_failed_question_raises(monkeypatch, capsys):
    """log_report_summary raises when a question failed; the alarms must already be out."""
    class Raising(_FakeBot):
        def log_report_summary(self, reports):
            raise RuntimeError("1 errors occurred while forecasting")

    with pytest.raises(RuntimeError):
        _main(monkeypatch, bot=Raising(failures=["q (RuntimeError)"]),
              listing={111: [_q("done", 60, 30, forecasted=True)]})
    assert "::error::Research failed" in capsys.readouterr().out


def test_dry_run_skips_the_coverage_check(monkeypatch):
    bot = _FakeBot()
    client = _main(monkeypatch, bot=bot, listing={111: [_q("missed", 60, 30)]}, dry_run=True)
    assert client.asked == []


def test_research_failures_are_counted(monkeypatch):
    """CkaiBot.run_research records a failed research call and forecasts without it."""
    import main

    bot = _bot()

    async def broken(self, question):
        raise RuntimeError("AskNews quota")

    monkeypatch.setattr(main.SpringTemplateBot2027, "run_research", broken)
    q = SimpleNamespace(page_url="https://example.test/q/9")
    assert asyncio.run(bot.run_research(q)) == ""
    assert bot.research_count == 1
    assert bot.research_failures == ["https://example.test/q/9 (RuntimeError)"]
