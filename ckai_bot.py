"""
CKAI forecasting bot.

A thin layer on top of Metaculus's template bot (main.py). main.py is left
untouched so each season's template update from Metaculus merges cleanly;
everything specific to this bot lives here.

What it adds to the template:
- Model ensemble: set FORECASTER_MODELS to a comma-separated list of models
  (for example one each from Anthropic, OpenAI and Google on OpenRouter).
  Each of the bot's predictions per question goes to the next model in the
  list, and the template's usual aggregation combines them. Each rationale in
  the posted comment is labelled with the model that wrote it.
- Model choice from environment variables, so models can change without a code
  edit: FORECASTER_MODELS, RESEARCHER_MODEL, SUMMARIZER_MODEL, PARSER_MODEL.
  REASONING_EFFORT (low, medium, high, ...) applies to OpenRouter forecasters;
  with it set, no custom temperature is sent and the timeout is longer.
  FORECASTER_MAX_TOKENS caps their output (thinking plus answer); it defaults
  to 32000 at low, medium and high effort.
  Anything left unset falls back to the template's defaults.
- Binary pooling from BINARY_POOL: median (default, the library's) or logodds
  (pooling.py, the mean of the draws' log-odds). Backtest-only until a screen
  (backtest/explore_pooling.py) and a confirmation run support it.
- Research errors don't cost the forecast: if the researcher (AskNews) raises,
  the bot logs a warning and forecasts with no research instead of dropping
  the question.
- Wikipedia research (wiki_research.py), set by WIKI_RESEARCH:
  off (default), fallback (when AskNews fails, finds nothing, or
  RESEARCHER_MODEL=no_research) or append (after AskNews, every question).
  WIKI_HELPER_MODEL picks the article titles and sections; it defaults to
  Haiku 5.5 on OpenRouter, the model the backtest used. Backtested on binary
  questions only.
- Dry run: `--dry-run` (or DRY_RUN=true) forecasts without publishing anything
  to Metaculus and saves the reports to ./forecast_reports for review.
- `--max-questions N` (test_questions mode): forecast only N bot-testing-area
  questions, spread across question types, for a small first run.
- Local development on a Claude subscription: models named `claude-cli/<id>`
  run through headless Claude Code (see claude_cli_llm.py). They are refused
  in CI, when publishing, outside the bot-testing area, and unless every LLM
  setting is a claude-cli model (research may also be no_research or
  asknews/news-summaries).
- Closed-question drill: `--mode closed_questions --dry-run --tournaments
  <slugs>` forecasts questions whose forecasting window has closed and whose
  resolution is still due, in past or current seasons on a fixed list, to test
  the pipeline on real question shapes. Dry run only; claude-cli models are
  allowed here too. `--results FILE` writes one JSON line per question.

Usage:
    uv run python ckai_bot.py --mode test_questions --dry-run
    uv run python ckai_bot.py --mode test_questions --dry-run --max-questions 3
    uv run python ckai_bot.py --mode closed_questions --dry-run --tournaments fall-futureeval-2026 --per-type 2
    uv run python ckai_bot.py --mode test_questions
    uv run python ckai_bot.py --mode tournament

Tournament rule to keep in mind: you may not run the bot on open or upcoming
tournament questions, look at its output and then change the bot. Test on the
bot-testing-area (mode test_questions) or on closed questions instead.
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import json
import logging
import math
import os
import random
import re
import signal
import sys
import threading
import time
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from typing import Literal, NamedTuple

import dotenv

from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (  # noqa: E402
    BinaryQuestion,
    ConditionalQuestion,
    DiscreteQuestion,
    NumericQuestion,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    PredictionTypes,
    ReasonedPrediction,
)
from forecasting_tools.data_models.questions import QuestionState  # noqa: E402
from forecasting_tools.helpers.metaculus_client import ApiFilter  # noqa: E402

from claude_cli_llm import (  # noqa: E402
    PLAIN,
    RESEARCH,
    ClaudeCliLlm,
    ClaudeCliCallFailed,
    ClaudeCliRefused,
    is_claude_cli,
    kill_running_calls,
    refuse_in_ci,
)
import numeric_guards  # noqa: E402
import pooling  # noqa: E402
import wiki_research  # noqa: E402
from main import SpringTemplateBot2027  # noqa: E402

dotenv.load_dotenv()
logger = logging.getLogger(__name__)

TRUE_VALUES = {"1", "true", "yes", "on"}

# The model the current prediction should use. Each prediction runs in its own
# asyncio task, so a context variable keeps concurrent predictions separate.
_current_forecaster: contextvars.ContextVar[GeneralLlm | None] = (
    contextvars.ContextVar("current_forecaster", default=None)
)


def _env(name: str) -> str | None:
    value = os.getenv(name)
    if value is None or not value.strip() or value.strip() == "REPLACE_ME":
        return None
    return value.strip()


def parse_model_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [m.strip() for m in raw.split(",") if m.strip()]


def make_llm(
    model: str, temperature: float = 0.3, purpose: str = "default"
) -> GeneralLlm:
    if is_claude_cli(model):
        return ClaudeCliLlm(
            model,
            mode=RESEARCH if purpose == "researcher" else PLAIN,
            temperature=temperature,
            allowed_tries=2,
        )
    return GeneralLlm(
        model=model,
        temperature=temperature,
        timeout=120,
        allowed_tries=2,
    )


REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
REASONING_TIMEOUT = 600  # seconds; high reasoning can take minutes per forecast


def reasoning_effort() -> str | None:
    """REASONING_EFFORT for the forecasters, or None to use each model's default."""
    value = _env("REASONING_EFFORT")
    if value is None:
        return None
    value = value.lower()
    if value not in REASONING_EFFORTS:
        raise ValueError(
            f"REASONING_EFFORT={value!r}: use one of {', '.join(REASONING_EFFORTS)}"
        )
    return value


# OpenRouter sets an Anthropic model's thinking budget to this share of
# max_tokens (openrouter.ai/docs/use-cases/reasoning-tokens); the rest is left
# for the answer.
THINKING_SHARE = {
    "none": Fraction(0),
    "minimal": Fraction("0.1"),
    "low": Fraction("0.2"),
    "medium": Fraction("0.5"),
    "high": Fraction("0.8"),
    "xhigh": Fraction("0.95"),
    "max": Fraction("0.95"),
}
MIN_ANSWER_TOKENS = 4000  # room the template's rationale and final answer need
MIN_THINKING_BUDGET = 1024  # OpenRouter's floor on the thinking budget
MAX_TOKENS_LIMIT = 128000
DEFAULT_MAX_TOKENS = 32000
DEFAULT_MAX_TOKENS_EFFORTS = ("low", "medium", "high")


def min_max_tokens(effort: str | None) -> int:
    """The smallest cap that leaves MIN_ANSWER_TOKENS after the thinking budget,
    which OpenRouter sets to max(cap * share, MIN_THINKING_BUDGET)."""
    share = THINKING_SHARE[effort or "none"]
    if share == 0:
        return MIN_ANSWER_TOKENS
    by_share = int(-(-MIN_ANSWER_TOKENS // (1 - share)))  # ceiling division on a Fraction
    return max(by_share, MIN_ANSWER_TOKENS + MIN_THINKING_BUDGET)


def forecaster_max_tokens(effort: str | None) -> int | None:
    """FORECASTER_MAX_TOKENS for OpenRouter forecasters, the default for this
    effort if unset, or None to send no cap."""
    raw = _env("FORECASTER_MAX_TOKENS")
    if raw is None:
        return DEFAULT_MAX_TOKENS if effort in DEFAULT_MAX_TOKENS_EFFORTS else None
    minimum = min_max_tokens(effort)
    if not (raw.isascii() and raw.isdigit()) or not minimum <= int(raw) <= MAX_TOKENS_LIMIT:
        raise ValueError(
            f"FORECASTER_MAX_TOKENS={raw!r}: use a whole number from {minimum} to "
            f"{MAX_TOKENS_LIMIT} (at REASONING_EFFORT={effort or 'unset'}, smaller caps leave "
            f"under {MIN_ANSWER_TOKENS} tokens for the answer after thinking)"
        )
    return int(raw)


class CappedForecasterLlm(GeneralLlm):
    """An OpenRouter forecaster that logs each call's length and token use, and
    warns when the answer was cut off at max_tokens. forecasting-tools passes a
    truncated answer on as if it were complete."""

    async def _call_litellm(self, prompt):
        start = time.monotonic()
        try:
            response = await super()._call_litellm(prompt)
        except BaseException as exc:
            logger.info(
                f"Forecaster call {self.model}: failed after {time.monotonic() - start:.0f}s "
                f"({type(exc).__name__}), cap {self.litellm_kwargs.get('max_tokens')}"
            )
            raise
        seconds = time.monotonic() - start
        try:
            finish_reason = response.choices[0].finish_reason
        except (AttributeError, IndexError, TypeError):
            finish_reason = None
        usage = getattr(response, "usage", None)
        completion = getattr(usage, "completion_tokens", None)
        details = getattr(usage, "completion_tokens_details", None)
        reasoning = getattr(details, "reasoning_tokens", None)
        cap = self.litellm_kwargs.get("max_tokens")
        logger.info(
            f"Forecaster call {self.model}: {seconds:.0f}s, {completion} completion tokens "
            f"({reasoning} reasoning), cap {cap}, finish_reason {finish_reason}"
        )
        if finish_reason == "length":
            logger.warning(
                f"Forecaster {self.model} hit max_tokens ({cap}) and its answer was cut off. "
                "Raise FORECASTER_MAX_TOKENS or lower REASONING_EFFORT."
            )
        return response


def make_forecaster(model: str) -> GeneralLlm:
    """A forecasting model, with REASONING_EFFORT and FORECASTER_MAX_TOKENS
    applied if set. Only OpenRouter models get them: litellm maps reasoning
    differently for providers called directly (a small Anthropic thinking
    budget, dropped or rejected values for OpenAI and Gemini). Reasoning models
    take no custom temperature, so none is sent with it. claude-cli models use
    Claude Code's own thinking settings."""
    effort = reasoning_effort()
    max_tokens = forecaster_max_tokens(effort)
    if is_claude_cli(model):
        return make_llm(model)
    if not model.startswith("openrouter/"):
        if effort is not None or _env("FORECASTER_MAX_TOKENS") is not None:
            logger.warning(
                f"REASONING_EFFORT and FORECASTER_MAX_TOKENS apply to openrouter/ models only; "
                f"{model} runs at its defaults."
            )
        return make_llm(model)
    kwargs: dict[str, object] = {}
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if effort is None:
        return CappedForecasterLlm(
            model=model, temperature=0.3, timeout=120, allowed_tries=2, **kwargs
        )
    return CappedForecasterLlm(
        model=model,
        temperature=None,
        timeout=REASONING_TIMEOUT,
        allowed_tries=2,
        reasoning_effort=effort,
        **kwargs,
    )


MODEL_SETTINGS = ("FORECASTER_MODELS", "RESEARCHER_MODEL", "SUMMARIZER_MODEL", "PARSER_MODEL",
                  "WIKI_HELPER_MODEL")

WIKI_MODES = ("off", "fallback", "append")
DEFAULT_WIKI_HELPER = "openrouter/anthropic/claude-haiku-5.5"
WIKI_DEADLINE = 600  # seconds for one question's Wikipedia research
NO_NEWS = "No articles were found."  # AskNewsSearcher's text when it finds nothing


def wiki_research_mode() -> str:
    """WIKI_RESEARCH: off (default), fallback or append. Raises ValueError otherwise."""
    value = (_env("WIKI_RESEARCH") or "off").lower()
    if value not in WIKI_MODES:
        raise ValueError(f"WIKI_RESEARCH={value!r}: use one of {', '.join(WIKI_MODES)}")
    return value


# Research settings allowed alongside claude-cli models: none, or AskNews news
# search. Only news-summaries: AskNews's deep-research presets run a model on
# AskNews's servers (and the deeper ones ask for premium sources).
ASKNEWS_PRESETS = ("asknews/news-summaries",)


def is_allowed_research_strategy(value: object) -> bool:
    return value == "no_research" or value in ASKNEWS_PRESETS


def asknews_credentials_problem() -> str | None:
    """Why AskNews can't run with the current settings, or None if it can."""
    placeholders = [
        var
        for var in ("ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET")
        if (os.getenv(var) or "").strip() and not _env(var)
    ]
    if placeholders:
        # The library reads the raw values and prefers this pair over an API key.
        return f"{' and '.join(placeholders)} still a placeholder; remove or fill in"
    if _env("ASKNEWS_API_KEY") or (_env("ASKNEWS_CLIENT_ID") and _env("ASKNEWS_SECRET")):
        return None
    return "ASKNEWS_API_KEY (or ASKNEWS_CLIENT_ID + ASKNEWS_SECRET) for AskNews research"


def uses_claude_cli() -> bool:
    """True if any model setting names a claude-cli model."""
    return any(
        "claude-cli/" in (_env(var) or "") for var in MODEL_SETTINGS
    )


def check_claude_cli_config(run_mode: str, publish: bool) -> None:
    """With claude-cli models, every setting must be one and the run must be a
    local dry run on the bot-testing area or the closed-question drill. Raises
    ClaudeCliRefused otherwise."""
    refuse_in_ci()
    if publish:
        raise ClaudeCliRefused(
            "claude-cli models are for dry runs only. Add --dry-run, or use API-key models to publish."
        )
    if run_mode not in ("test_questions", "closed_questions", "benchmark_questions"):
        raise ClaudeCliRefused(
            "claude-cli models run only on the bot-testing area (--mode test_questions), on closed "
            "questions (--mode closed_questions) or on the pinned bot-benchmarking questions "
            "(--mode benchmark_questions). Running on open tournament questions and then "
            "changing the bot breaks the tournament rules."
        )
    forecasters = parse_model_list(_env("FORECASTER_MODELS"))
    problems = []
    if not forecasters or not all(is_claude_cli(m) for m in forecasters):
        problems.append("FORECASTER_MODELS")
    researcher = _env("RESEARCHER_MODEL")
    if not (is_allowed_research_strategy(researcher) or is_claude_cli(researcher)):
        problems.append(
            "RESEARCHER_MODEL (claude-cli/..., no_research, or one of " + ", ".join(ASKNEWS_PRESETS) + ")"
        )
    elif researcher in ASKNEWS_PRESETS and asknews_credentials_problem():
        problems.append(asknews_credentials_problem())
    for var in ("SUMMARIZER_MODEL", "PARSER_MODEL"):
        if not is_claude_cli(_env(var)):
            problems.append(var)
    if (wiki_research_mode() != "off" or _env("WIKI_HELPER_MODEL")) and not is_claude_cli(
        _env("WIKI_HELPER_MODEL")
    ):
        problems.append("WIKI_HELPER_MODEL")
    if problems:
        raise ClaudeCliRefused(
            "With claude-cli models, every LLM setting must be a claude-cli model (research may "
            "also be no_research or AskNews), so no library default is used. Set: "
            + ", ".join(problems)
        )


# Closed-question drill (benchmarks/PLAN-before-dec5.md). Metaculus allows testing
# on closed tournament questions. Only these seasons, never a live one: add a
# season here only once its forecasting has ended or the bot isn't entered in it.
CLOSED_DRILL_TOURNAMENTS: dict[str, int] = {
    "spring-aib-2026": 32916,
    "summer-futureeval-2026": 33022,
    "fall-futureeval-2026": 33121,
}


class DrillRefused(RuntimeError):
    """The closed-question drill was asked to do something it must not."""


class DrillOptions(NamedTuple):
    slugs: tuple[str, ...]
    per_type: int | None
    seed: int
    results: Path | None


def check_drill_slugs(slugs) -> None:
    unknown = [s for s in slugs if s not in CLOSED_DRILL_TOURNAMENTS]
    if not slugs or unknown:
        raise DrillRefused(
            "The closed-question drill runs only on these tournaments: "
            + ", ".join(CLOSED_DRILL_TOURNAMENTS)
            + (". Not allowed: " + ", ".join(map(str, unknown)) if unknown else ". None given.")
        )


def _as_utc(t: datetime | None) -> datetime | None:
    if t is None:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def closed_drill_problem(question: MetaculusQuestion, slugs, now: datetime) -> str | None:
    """Why the drill must not forecast this question, or None if it may. It must
    be closed (not upcoming, open or resolved), due to resolve after `now`, and in
    one of the drill's tournaments. A resolved question would meet the template's
    "Today is" date and the parser's already-resolved rule, which never happen live.
    Conditional questions are refused: their branches carry states of their own.
    Each question is checked when the batch starts, not again before its own forecast."""
    if isinstance(question, ConditionalQuestion):
        return "conditional questions aren't drilled"
    if question.state != QuestionState.CLOSED:
        state = question.state.value if question.state else "unknown"
        return f"state is {state}, not closed"
    due = _as_utc(question.scheduled_resolution_time)
    if due is None or due <= now:
        return "its scheduled resolution is not in the future"
    if not set(question.tournament_slugs) & set(slugs):
        return "it is not in the drill's tournaments"
    return None


def fetch_closed_drill_questions(client: MetaculusClient, slugs) -> list[MetaculusQuestion]:
    """Every question in the drill's tournaments that the drill may forecast.
    The API is asked for closed questions due to resolve later; each one is
    checked again here."""
    check_drill_slugs(slugs)
    now = datetime.now(timezone.utc)
    api_filter = ApiFilter(
        allowed_tournaments=[CLOSED_DRILL_TOURNAMENTS[s] for s in slugs],
        allowed_statuses=["closed"],
        scheduled_resolve_time_gt=now,
        group_question_mode="unpack_subquestions",
    )
    # Fetched outside the bot's asyncio.run.
    questions = asyncio.run(
        client.get_questions_matching_filter(
            api_filter, num_questions=10_000, error_if_question_target_missed=False
        )
    )
    kept = [q for q in questions if closed_drill_problem(q, slugs, now) is None]
    if len(kept) != len(questions):
        logger.warning(f"Closed-question drill: left out {len(questions) - len(kept)} questions the check refused")
    return kept


def sample_per_type(questions: Sequence[MetaculusQuestion], per_type: int | None, seed: int) -> list[MetaculusQuestion]:
    """All questions, or a seeded sample of up to per_type of each question type,
    in a stable order (type name, then question id)."""
    by_type: dict[str, list[MetaculusQuestion]] = {}
    for q in sorted(questions, key=lambda q: (type(q).__name__, q.id_of_question or 0)):
        by_type.setdefault(type(q).__name__, []).append(q)
    rng = random.Random(seed)
    picked: list[MetaculusQuestion] = []
    for _, group in sorted(by_type.items()):
        if per_type is not None and len(group) > per_type:
            chosen = set(rng.sample(range(len(group)), per_type))
            group = [q for i, q in enumerate(group) if i in chosen]
        picked += group
    return picked


def draw_key(question: MetaculusQuestion) -> tuple[str, int | None]:
    """The key draws are recorded under: the page URL and the question id, so the subquestions of a
    group post (one URL) keep separate draws. The id can be None on a constructed question."""
    return (str(question.page_url), question.id_of_question)


def draw_rows(draws: dict[tuple[str, int | None], list[tuple[str, object]]] | None,
              question: MetaculusQuestion) -> list[dict]:
    """A question's individual forecasts for a results file: model and full forecast, one per draw."""
    rows = []
    for model, value in (draws or {}).get(draw_key(question), []):
        try:
            rows.append({"model": model, **forecast_fields(value)})
        except Exception as exc:  # one bad draw must not lose the row
            rows.append({"model": model, "forecast_error": f"{type(exc).__name__}: {str(exc)[:500]}"})
    return rows


def write_drill_results(
    path: Path,
    questions: Sequence[MetaculusQuestion],
    reports: Sequence,
    draws: dict[tuple[str, int | None], list[tuple[str, object]]] | None = None,
) -> None:
    """One JSON line per question: lost or not, the errors, minutes taken, the pooled forecast and, with draws,
    each draw's model and full forecast."""
    rows = []
    for q, report in zip(questions, reports, strict=True):
        row: dict = {"url": q.page_url, "question_id": q.id_of_question, "type": type(q).__name__}
        if isinstance(report, BaseException):
            row.update(lost=True, error=f"{type(report).__name__}: {str(report)[:4000]}")
        else:
            row.update(
                lost=False,
                errors=[str(e)[:2000] for e in report.errors],
                minutes=report.minutes_taken,
                prediction=str(report.prediction)[:1000],
            )
            if draws is not None:
                try:
                    row["forecast"] = forecast_fields(report.prediction)
                except Exception as exc:
                    row["forecast_error"] = f"{type(exc).__name__}: {str(exc)[:2000]}"
                row["draws"] = draw_rows(draws, q)
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


# Bot-benchmarking dry run (benchmarks/PLAN-benchmark-32979.md v2; Chris, Dec 3: option A). Dry runs only, on
# a pinned list of open questions in Metaculus's bot-benchmarking question list whose posts are in no tournament
# and no competition series. The list's hash is pinned here, so widening it needs a code change. The bot account
# has "forecaster" permission on this project, so a published forecast would count: only the dry-run checks
# (main, _run and forecast_questions) prevent it.
BENCHMARK_PROJECT = 32979
BENCHMARK_SERIES = "bot-benchmarking-question-list"
BENCHMARK_IDS = Path(__file__).resolve().parent / "backtest" / "data" / "benchmark-32979" / "ids-v2.json"
BENCHMARK_IDS_SHA256 = "0ba9b868f01f39cd654590872e5f56358a48f27ecf2805ca9277276c56444a80"
BENCHMARK_EXCLUDED_WORDS = ("minibench", "futureeval", "aib", "cup")


class BenchmarkRefused(RuntimeError):
    """The bot-benchmarking dry run was asked to do something it must not."""


def load_benchmark_ids(path: Path | None = None, sha256: str | None = None) -> frozenset[int]:
    """The pinned question ids. Refuses a missing file or one whose hash differs from the pinned one."""
    import hashlib

    path = path or BENCHMARK_IDS
    want = sha256 or BENCHMARK_IDS_SHA256
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise BenchmarkRefused(f"The benchmark id list {path} can't be read ({exc.__class__.__name__})") from None
    if hashlib.sha256(data).hexdigest() != want:
        raise BenchmarkRefused(f"The benchmark id list {path} doesn't match its pinned SHA-256")
    return frozenset(int(x["question_id"]) for x in json.loads(data)["questions"])


def benchmark_problem(question: MetaculusQuestion, ids: frozenset[int]) -> str | None:
    """Why the benchmark dry run must not forecast this question, or None if it may."""
    if isinstance(question, ConditionalQuestion):
        return "conditional questions aren't run"
    if question.id_of_question not in ids:
        return "it is not in the pinned benchmark list"
    if question.state != QuestionState.OPEN:
        state = question.state.value if question.state else "unknown"
        return f"state is {state}, not open"
    slugs = [s.lower() for s in question.tournament_slugs]
    # The library gives a post's tournament slugs, or its question series when it has no tournament.
    if BENCHMARK_SERIES not in slugs:
        return "its post is in a tournament or not in the bot-benchmarking question list"
    if any(w in s for s in slugs for w in BENCHMARK_EXCLUDED_WORDS):
        return "its post is in a competition series"
    return None


def fetch_benchmark_questions(client: MetaculusClient, ids: frozenset[int]) -> list[MetaculusQuestion]:
    api_filter = ApiFilter(
        allowed_tournaments=[BENCHMARK_PROJECT],
        allowed_statuses=["open"],
        group_question_mode="unpack_subquestions",
    )
    questions = asyncio.run(
        client.get_questions_matching_filter(
            api_filter, num_questions=10_000, error_if_question_target_missed=False
        )
    )
    kept = [q for q in questions if benchmark_problem(q, ids) is None]
    missing = sorted(ids - {q.id_of_question for q in kept})
    if missing:
        logger.warning(f"Benchmark dry run: {len(missing)} pinned questions aren't open and eligible any more: {missing}")
    return sorted(kept, key=lambda q: q.id_of_question or 0)


def forecast_fields(prediction) -> dict:
    """The full forecast for the results file: binary p, multiple-choice probabilities, or the declared
    percentiles and the 201-point CDF of a numeric, discrete or date forecast."""
    from forecasting_tools.data_models.multiple_choice_report import PredictedOptionList
    from forecasting_tools.data_models.numeric_report import NumericDistribution

    if isinstance(prediction, bool):
        return {"raw": str(prediction)}
    if isinstance(prediction, (int, float)):
        return {"p": float(prediction)}
    if isinstance(prediction, PredictedOptionList):
        return {"probs": {o.option_name: float(o.probability) for o in prediction.predicted_options}}
    if isinstance(prediction, NumericDistribution):
        return {
            "percentiles": [[float(p.percentile), float(p.value)] for p in prediction.declared_percentiles],
            "cdf": [float(p.percentile) for p in prediction.get_cdf()],
        }
    return {"raw": str(prediction)}


def write_benchmark_results(
    path: Path,
    questions: Sequence[MetaculusQuestion],
    reports: Sequence,
    draws: dict[tuple[str, int | None], list[tuple[str, object]]] | None = None,
) -> None:
    """One JSON line per question, with the full forecast (no truncation) and, with draws, each draw's model
    and full forecast."""
    rows = []
    for q, report in zip(questions, reports, strict=True):
        row: dict = {"url": q.page_url, "question_id": q.id_of_question, "type": type(q).__name__}
        if isinstance(report, BaseException):
            row.update(lost=True, error=f"{type(report).__name__}: {str(report)[:4000]}")
        else:
            row.update(lost=False, errors=[str(e)[:2000] for e in report.errors], minutes=report.minutes_taken)
            try:
                row["forecast"] = forecast_fields(report.prediction)
            except Exception as exc:  # one bad distribution must not lose the other rows
                row["forecast_error"] = f"{type(exc).__name__}: {str(exc)[:2000]}"
            if draws is not None:
                row["draws"] = draw_rows(draws, q)
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def llms_from_env() -> dict[str, str | GeneralLlm]:
    """LLM overrides from environment variables. Unset purposes keep the template defaults."""
    llms: dict[str, str | GeneralLlm] = {}
    forecasters = parse_model_list(_env("FORECASTER_MODELS"))
    if forecasters:
        llms["default"] = make_forecaster(forecasters[0])
    for purpose, var in (
        ("researcher", "RESEARCHER_MODEL"),
        ("summarizer", "SUMMARIZER_MODEL"),
        ("parser", "PARSER_MODEL"),
    ):
        value = _env(var)
        if not value:
            continue
        # asknews/..., smart-searcher/... and keenable are strategy names, not LLMs.
        if purpose == "researcher" and "claude-cli/" in value and not is_claude_cli(value):
            raise ClaudeCliRefused(
                f"RESEARCHER_MODEL={value}: a search strategy would call claude-cli outside "
                "the backend. Use claude-cli/<model id> directly."
            )
        if purpose == "researcher" and (
            value.startswith("asknews/")
            or value.startswith("smart-searcher/")
            or value in ("no_research", "keenable")
        ):
            llms[purpose] = value
        else:
            llms[purpose] = make_llm(value, temperature=0.1, purpose=purpose)
    return llms


def prompt_version() -> str:
    """PROMPT_VERSION: template (default) or v2 (prompts_v2.py, binary questions only)."""
    from prompts_v2 import PROMPT_VERSIONS

    value = (_env("PROMPT_VERSION") or "template").strip().lower()
    if value not in PROMPT_VERSIONS:
        raise ValueError(f"PROMPT_VERSION must be one of {', '.join(PROMPT_VERSIONS)}, not {value!r}")
    return value


def prompt_arm() -> str:
    """PROMPT_ARM: a round-9 backtest arm (prompts_r9.py); template (default) changes nothing."""
    from prompts_r9 import ARMS

    value = (_env("PROMPT_ARM") or "template").strip().lower()
    if value not in ARMS:
        raise ValueError(f"PROMPT_ARM must be one of {', '.join(ARMS)}, not {value!r}")
    return value


def numeric_percentiles() -> int:
    """NUMERIC_PERCENTILES: 6 (default, the template) or 11 (1, 5, 10, ..., 95, 99; prompts_r9's num11 edit),
    for continuous numeric questions."""
    value = (_env("NUMERIC_PERCENTILES") or "6").strip()
    if value not in ("6", "11"):
        raise ValueError(f"NUMERIC_PERCENTILES must be 6 or 11, not {value!r}")
    return int(value)


def numeric_tail_floor() -> float:
    """NUMERIC_TAIL_FLOOR: after pooling, at least this probability beyond each open bound of a continuous
    numeric question (numeric_tails.py); 0 (default) is off."""
    raw = (_env("NUMERIC_TAIL_FLOOR") or "0").strip()
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"NUMERIC_TAIL_FLOOR must be a number from 0 to 0.2, not {raw!r}") from None
    if not 0 <= value <= 0.2:
        raise ValueError(f"NUMERIC_TAIL_FLOOR must be from 0 to 0.2, not {value}")
    return value


def binary_pool() -> str:
    """BINARY_POOL: median (default, the library's pooling) or logodds (pooling.py: the mean of the clipped
    forecasts' log-odds), for binary questions."""
    value = (_env("BINARY_POOL") or "median").strip().lower()
    if value not in pooling.BINARY_POOLS:
        raise ValueError(f"BINARY_POOL must be one of {', '.join(pooling.BINARY_POOLS)}, not {value!r}")
    return value


def prompt_evidence() -> bool:
    """PROMPT_EVIDENCE: on adds the round-4 evidence-and-window step to binary prompts; off (default)."""
    value = (_env("PROMPT_EVIDENCE") or "off").strip().lower()
    if value not in ("on", "off"):
        raise ValueError(f"PROMPT_EVIDENCE must be on or off, not {value!r}")
    return value == "on"


class LiveWiki:
    """Wikipedia research for one bot run.

    One time point per run (the first fetch), so every question shares the
    Current events portal pages, fetched once, lazily. Questions take turns
    (Wikipedia requests go one at a time anyway), and each question's deadline
    starts when its turn does, so a long queue isn't mistaken for a failure.
    A Wikipedia failure switches it off for the rest of the run (the circuit
    breaker) and closes the API, so requests queued behind it fail at once; a
    question that only runs past its deadline is skipped on its own."""

    def __init__(self, helper: GeneralLlm, api: wiki_research.Api | None = None):
        self.helper = helper
        self.api = api or wiki_research.live_api()
        self.freeze: datetime | None = None
        self.off = False
        self._lock = threading.Lock()
        # One per event loop: tournament mode runs two asyncio.run calls.
        self._turns: dict[asyncio.AbstractEventLoop, asyncio.Semaphore] = {}

    def _turn(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        with self._lock:
            if loop not in self._turns:
                self._turns[loop] = asyncio.Semaphore(1)
            return self._turns[loop]

    def trip(self, reason: str) -> None:
        if not self.off:
            logger.warning(f"Wikipedia research off for the rest of this run: {reason}")
        self.off = True
        self.api.close()

    async def research(self, question: MetaculusQuestion) -> str:
        """The Wikipedia text for a question, or "" if there is none or it failed."""
        async with self._turn():
            return await self._research(question)

    async def _research(self, question: MetaculusQuestion) -> str:
        if self.off:
            return ""
        with self._lock:
            if self.freeze is None:
                self.freeze = datetime.now(timezone.utc).replace(microsecond=0)
        q = {
            "question": question.question_text,
            "criteria": question.resolution_criteria or "",
            "freeze_datetime": self.freeze.isoformat(),
        }
        try:
            row = await asyncio.wait_for(
                wiki_research.research_for(q, self.helper, self.api, include_today=True),
                WIKI_DEADLINE,
            )
        except ClaudeCliRefused:
            raise
        except (wiki_research.WikiStopped, wiki_research.WikiLeak) as exc:
            self.trip(f"{exc.__class__.__name__}: {exc}")
            return ""
        except (asyncio.TimeoutError, TimeoutError):
            logger.warning(f"Wikipedia research for {question.page_url} ran past {WIKI_DEADLINE} s; skipped")
            return ""
        except Exception as exc:  # e.g. a helper reply without JSON: this question only
            logger.warning(f"Wikipedia research failed for {question.page_url}: {exc.__class__.__name__}: {exc}")
            return ""
        logger.info(
            f"Wikipedia research for {question.page_url}: "
            + ", ".join(f"{a['title']} (rev {a['revid']})" for a in row["articles"])
            + f"; {row['portal_items']} portal items"
        )
        return "" if row["text"] == wiki_research.NO_ARTICLES else row["text"]


class CkaiBot(SpringTemplateBot2027):
    """The template bot with a round-robin model ensemble for forecasting."""

    def __init__(self, *args, forecaster_models: list[str] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._forecasters: list[GeneralLlm] = [
            make_forecaster(m) for m in (forecaster_models or [])
        ]
        self._next_forecaster = 0
        self._wiki_mode = wiki_research_mode()
        self._wiki: LiveWiki | None = None
        self._wiki_parts: dict[str, str] = {}
        self._prompt_version = prompt_version()
        self._prompt_arm = prompt_arm()
        self._numeric_percentiles = numeric_percentiles()
        self._numeric_tail_floor = numeric_tail_floor()
        self._prompt_evidence = prompt_evidence()
        self._binary_pool = binary_pool()
        # Every successful draw per question, in the order it finished: (model, prediction). Written to the
        # drill and benchmark results files, so pooling can be rescored offline without new model calls.
        self.draws: dict[tuple[str, int | None], list[tuple[str, object]]] = {}
        self._reverse_binary = False  # backtest only (round 4, X1): ask for P(No) instead
        # Per run: questions researched, and those whose research raised (AskNews
        # out of quota, for example); main() alarms on the second.
        self.research_count = 0
        self.research_failures: list[str] = []
        if self._wiki_mode != "off":
            helper = make_llm(
                _env("WIKI_HELPER_MODEL") or DEFAULT_WIKI_HELPER, temperature=0, purpose="wiki_helper"
            )
            self._wiki = LiveWiki(helper)
        self._claude_cli = any(
            is_claude_cli(llm)
            for llm in [*self._llms.values(), *self._forecasters, *([self._wiki.helper] if self._wiki else [])]
        )
        if self._claude_cli:
            self._check_claude_cli_bot()

    def _check_claude_cli_bot(self) -> None:
        """Checked after the library has filled in defaults, so none can slip in."""
        refuse_in_ci()
        if self.publish_reports_to_metaculus:
            raise ClaudeCliRefused("claude-cli models are for dry runs only; publishing is on.")
        # Instances only: a bare "claude-cli/..." string would become a plain
        # GeneralLlm in the library and go through litellm.
        not_cli = [
            purpose
            for purpose, llm in self._llms.items()
            if not (
                isinstance(llm, ClaudeCliLlm)
                # A research strategy counts only if set explicitly: the library
                # picks AskNews by default whenever its keys are present.
                or (
                    purpose == "researcher"
                    and is_allowed_research_strategy(llm)
                    and llm == _env("RESEARCHER_MODEL")
                )
            )
        ]
        not_cli += [llm.model for llm in self._forecasters if not isinstance(llm, ClaudeCliLlm)]
        if self._wiki and not isinstance(self._wiki.helper, ClaudeCliLlm):
            not_cli.append("WIKI_HELPER_MODEL")
        if not_cli:
            raise ClaudeCliRefused(
                "With claude-cli models, every model must be one. Not claude-cli: "
                + ", ".join(not_cli)
            )

    # Set by the closed-question drill: its tournaments. None for every other run.
    closed_drill_slugs: frozenset[str] | None = None
    # Set by the bot-benchmarking dry run: the pinned question ids. None for every other run.
    benchmark_ids: frozenset[int] | None = None

    async def forecast_questions(self, questions: Sequence[MetaculusQuestion], *args, **kwargs):  # type: ignore[override]
        if self._claude_cli:
            # Checked again here: publishing could have been switched on after the bot was built.
            self._check_claude_cli_bot()
        if self.benchmark_ids is not None:
            if self.publish_reports_to_metaculus:
                raise BenchmarkRefused("The benchmark run is a dry run; publishing is on.")
            refused = [
                f"{q.page_url} ({problem})"
                for q in questions
                if (problem := benchmark_problem(q, self.benchmark_ids))
            ]
            if refused:
                raise BenchmarkRefused(
                    "The benchmark run forecasts only the pinned open questions. Not allowed: "
                    + "; ".join(refused[:5])
                )
        elif self.closed_drill_slugs is not None:
            check_drill_slugs(sorted(self.closed_drill_slugs))
            if self.publish_reports_to_metaculus:
                raise DrillRefused("The closed-question drill is a dry run; publishing is on.")
            now = datetime.now(timezone.utc)
            refused = [
                f"{q.page_url} ({problem})"
                for q in questions
                if (problem := closed_drill_problem(q, self.closed_drill_slugs, now))
            ]
            if refused:
                raise DrillRefused(
                    "The closed-question drill forecasts only closed questions in its tournaments that "
                    "resolve later. Not allowed: " + "; ".join(refused[:5])
                )
        elif self._claude_cli:
            outside = [
                q.page_url for q in questions if set(q.tournament_slugs) != {"bot-testing-area"}
            ]
            if outside:
                raise ClaudeCliRefused(
                    "claude-cli models run only on questions in the bot-testing area and "
                    "nowhere else. Not allowed: " + ", ".join(str(u) for u in outside[:5])
                )
        return await super().forecast_questions(questions, *args, **kwargs)

    async def run_research(self, question: MetaculusQuestion) -> str:
        """The template's research, which no longer fails the question when it
        raises, plus Wikipedia per WIKI_RESEARCH."""
        failed = False
        self.research_count += 1
        try:
            research = await super().run_research(question)
        except (ClaudeCliRefused, ClaudeCliCallFailed):
            raise  # claude-cli runs are local dry runs: a failed call should show, not pass as no research
        except Exception as exc:  # e.g. AskNews out of credit: forecast without research
            logger.warning(
                f"Research failed for {question.page_url}; forecasting without it. "
                f"{exc.__class__.__name__}: {str(exc)[:300]}"
            )
            research, failed = "", True
            self.research_failures.append(f"{question.page_url} ({exc.__class__.__name__})")
        if self._wiki is None:
            return research
        if self._wiki_mode == "fallback" and not (
            failed
            or not research.strip()
            or NO_NEWS in research
            or _env("RESEARCHER_MODEL") == "no_research"
        ):
            return research
        wiki_text = await self._wiki.research(question)
        if not wiki_text:
            return research
        self._wiki_parts[str(question.page_url)] = wiki_text.strip()
        joined = wiki_research.join_research(research, wiki_text)
        logger.info(f"Research with Wikipedia for URL {question.page_url}:\n{joined}")
        return joined

    async def summarize_research(self, question: MetaculusQuestion, research: str) -> str:
        """The summary isn't used to forecast (use_research_summary_to_forecast
        is off) but goes in the report; leave the Wikipedia text out of it to
        save summarizer tokens."""
        wiki_text = self._wiki_parts.get(str(question.page_url))
        if wiki_text and research.endswith(wiki_text):
            research = research[: -len(wiki_text)].strip()
            if not research:
                return "Research was Wikipedia articles only; not summarized."
        return await super().summarize_research(question, research)

    async def _run_forecast_on_binary(self, question, research: str):
        if self._prompt_version != "v2":
            return await super()._run_forecast_on_binary(question, research)
        import main
        from prompts_v2 import binary_prompt_v2

        prompt = binary_prompt_v2(
            question.question_text, question.background_info, question.resolution_criteria,
            question.fine_print, research, main.datetime.now().strftime("%Y-%m-%d"),
            self._get_conditional_disclaimer_if_necessary(question),
        )
        return await self._binary_prompt_to_forecast(question, prompt)

    async def _binary_prompt_to_forecast(self, question, prompt: str):
        from prompts_r4 import add_evidence_step, reverse_wrap

        if self._prompt_evidence:
            prompt = add_evidence_step(prompt)
        if self._reverse_binary:
            prompt = reverse_wrap(prompt)
        prompt = self._apply_arm("binary", prompt, question)
        if self._prompt_arm == "bin-premortem":  # round 9: a second call argues against the first answer
            import prompts_r9

            first = await self.get_llm("default", "llm").invoke(prompt)
            result = await super()._binary_prompt_to_forecast(question, prompts_r9.premortem_prompt(prompt, first))
            result.reasoning = f"{result.reasoning}\n\n{prompts_r9.FIRST_ANSWER_MARK}\n{first}"  # kept for analysis
            return result
        return await super()._binary_prompt_to_forecast(question, prompt)

    async def _aggregate_predictions(self, predictions, question):  # type: ignore[override]
        """The library's pooling (BINARY_POOL for binary questions), then NUMERIC_TAIL_FLOOR on continuous
        numeric questions."""
        if self._binary_pool != "median" and isinstance(question, BinaryQuestion):
            aggregate = pooling.pool_binary(predictions, self._binary_pool)
            logger.info(f"Binary pool {self._binary_pool} for {question.page_url}: {aggregate:.4f} from {predictions}")
            return aggregate
        aggregate = await super()._aggregate_predictions(predictions, question)
        if self._numeric_tail_floor > 0:
            import numeric_tails

            floored = numeric_tails.floor_prediction(aggregate, question, self._numeric_tail_floor)
            if floored is not aggregate:
                logger.info(f"Tail floor {self._numeric_tail_floor} applied for {question.page_url}.")
            aggregate = floored
        return aggregate

    def _apply_arm(self, kind: str, prompt: str, question) -> str:
        """Round-9 backtest arms (prompts_r9.py). The default, template, returns the prompt unchanged."""
        if self._prompt_arm == "template":
            return prompt
        import prompts_r9

        return prompts_r9.apply(self._prompt_arm, kind, prompt, question)

    # ---- Guards G1 and G2 (numeric_guards.py; benchmarks/PLAN-numeric-guards.md) ----
    # Both overrides repeat the template's (main.py) forecaster call and parsing
    # instructions word for word; tests/test_numeric_guards_offline.py pins them to
    # the template so a template update that changes them fails a test.

    async def _multiple_choice_prompt_to_forecast(self, question, prompt: str):
        import main
        from forecasting_tools import PredictedOption, clean_indents

        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}

            The text you are parsing may prepend these options with some variation of "Option" which you should remove if not part of the option names I just gave you.
            Additionally, you may sometimes need to parse a 0% probability. Please do not skip options with 0% but rather make it an entry in your final list with 0% probability.
            {self._create_resolved_question_parsing_message()}
            """
        )
        prompt = self._apply_arm("multiple_choice", prompt, question)
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")

        labelled = numeric_guards.read_option_labels(reasoning, question.options)
        if labelled is not None:
            try:
                predicted_option_list, rescaled_from = numeric_guards.build_option_list(labelled, question.options)
            except ValueError as exc:
                logger.warning(f"Guard G1: the Option_ lines for {question.page_url} don't make a forecast ({exc}); parsing.")
            else:
                logger.info(f"Guard G1: read the Option_ lines for {question.page_url} in question order.")
                if rescaled_from is not None:
                    logger.warning(
                        f"Guard G1: option probabilities for {question.page_url} summed to {rescaled_from:.3f}; "
                        "rescaled to 1."
                    )
                logger.info(f"Forecasted URL {question.page_url} with prediction: {predicted_option_list}.")
                return ReasonedPrediction(prediction_value=predicted_option_list, reasoning=reasoning)

        async def parse(instructions: str) -> list[PredictedOption]:
            return await main.structure_output(
                text_to_structure=reasoning,
                output_type=list[PredictedOption],
                model=self.get_llm("parser", "llm"),
                num_validation_samples=self._structure_output_validation_samples,
                additional_instructions=instructions,
            )

        parsed = await parse(parsing_instructions)
        try:
            predicted_option_list, rescaled_from = numeric_guards.build_option_list(parsed, question.options)
        except ValueError as exc:
            # The template's sum check used to trigger the parser's retries; give one re-parse instead.
            logger.warning(f"Guard G1: {question.page_url}: {exc}; re-parsing.")
            try:
                parsed = await parse(
                    parsing_instructions + "\n" + numeric_guards.mc_reparse_instructions(question.options)
                )
                predicted_option_list, rescaled_from = numeric_guards.build_option_list(parsed, question.options)
            except ValueError as again:
                raise ValueError(
                    f"Guard G1: still failing after the re-parse for {question.page_url}: {again}"
                ) from again
        if rescaled_from is not None:
            logger.warning(
                f"Guard G1: option probabilities for {question.page_url} summed to {rescaled_from:.3f}; rescaled to 1."
            )
        logger.info(f"Forecasted URL {question.page_url} with prediction: {predicted_option_list}.")
        return ReasonedPrediction(prediction_value=predicted_option_list, reasoning=reasoning)

    def _numeric_parsing_instructions(self, question) -> str:
        from forecasting_tools import clean_indents

        return clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a numeric question.
            - This text is trying to answer the numeric question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - When parsing the text, please make sure to give the values (the ones assigned to percentiles) in terms of the correct units.
            - The units for the forecast are: {question.unit_of_measure}
            - Your work will be shown publicly with these units stated verbatim after the numbers your parse.
            - As an example, someone else guessed that the answer will be between {question.lower_bound} {question.unit_of_measure} and {question.upper_bound} {question.unit_of_measure}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - If the answer doesn't give the answer in the correct units, you should parse it in the right units. For instance if the answer gives numbers as $500,000,000 and units are "B $" then you should parse the answer as 0.5 (since $500,000,000 is $0.5 billion).
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            - Turn any values that are in scientific notation into regular numbers.
            """
        )

    async def _numeric_prompt_to_forecast(self, question, prompt: str):
        import main
        from forecasting_tools import NumericDistribution, Percentile

        prompt = self._apply_arm("numeric", prompt, question)
        if self._numeric_percentiles == 11 and not isinstance(question, DiscreteQuestion) and self._prompt_arm != "num11":
            import prompts_r9

            prompt = prompts_r9.apply("num11", "numeric", prompt, question)
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = self._numeric_parsing_instructions(question)

        async def parse(instructions: str) -> list[Percentile]:
            return await main.structure_output(
                reasoning,
                list[Percentile],
                model=self.get_llm("parser", "llm"),
                additional_instructions=instructions,
                num_validation_samples=self._structure_output_validation_samples,
            )

        percentile_list = await parse(parsing_instructions)
        problem = numeric_guards.units_mismatch(percentile_list, reasoning, question)
        if problem:
            logger.warning(f"Guard G2: units mismatch suspected for {question.page_url}: {problem}; re-parsing.")
            percentile_list = await parse(
                parsing_instructions + "\n" + numeric_guards.reparse_instructions(question)
            )
            problem = numeric_guards.units_mismatch(percentile_list, reasoning, question)
            if problem:
                raise ValueError(f"Guard G2: units mismatch suspected for {question.page_url}: {problem}")
            logger.warning(f"Guard G2: the re-parse for {question.page_url} fixed the units.")
        percentile_list = self._guard_g3(percentile_list, reasoning, question)
        percentile_list = numeric_guards.separate_low_repeats(percentile_list, question)
        prediction = NumericDistribution.from_question(percentile_list, question)
        prediction.get_cdf()  # raises here if unusable: this draw is dropped, not the whole question at pooling
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    # ---- Guards G3 and G4 (numeric_guards.py; benchmarks/PLAN-dryrun-fixes.md, local) ----

    def _guard_g3(self, percentile_list, reasoning: str, question):
        """Fit a forecast that reaches too far past the range, when the parsed values match what the
        forecaster wrote. A forecast in no need of a fit is returned unchanged. One that can't be fitted
        (a likely units or parse slip) raises ValueError, so the draw is dropped: forecasting-tools
        rejected these itself up to 0.3.7, but 0.3.8 accepts any value past an open bound."""
        fit = numeric_guards.fit_to_bounds(percentile_list, question)
        if fit.note is None:
            return percentile_list
        problem = None
        if not fit.fitted:
            problem = fit.note
        elif not numeric_guards.parsed_matches_written(percentile_list, reasoning, question):
            problem = "not fitted: the parsed values don't match the forecaster's written percentiles"
        if problem:
            logger.warning(f"Guard G3: {problem} for {question.page_url}; the draw is dropped.")
            raise ValueError(f"Guard G3: {problem} for {question.page_url}")
        logger.warning(f"Guard G3: fitted to bounds for {question.page_url}: {fit.note}")
        return fit.percentiles

    async def _date_prompt_to_forecast(self, question, prompt: str):
        """main.py's date method, copied (main.py stays Metaculus's), with G4 (one re-ask when a date is
        before today; the second answer is kept) and G3 added. The
        forecaster call and parser instructions are pinned to the template by
        tests/test_numeric_guards_offline.py::test_pin_date_matches_template."""
        import main
        from forecasting_tools import DatePercentile, NumericDistribution, Percentile, clean_indents

        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a date question.
            - This text is trying to answer the question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - As an example, someone else guessed that the answer will be between {question.lower_bound} and {question.upper_bound}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - The output is given as dates/times please format it into a valid datetime parsable string. Assume midnight UTC if no hour is given.
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            """
        )

        async def forecast(text_prompt: str):
            reasoning = await self.get_llm("default", "llm").invoke(text_prompt)
            logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
            date_percentile_list: list[DatePercentile] = await main.structure_output(
                reasoning,
                list[DatePercentile],
                model=self.get_llm("parser", "llm"),
                additional_instructions=parsing_instructions,
                num_validation_samples=self._structure_output_validation_samples,
            )
            percentile_list = [
                Percentile(
                    percentile=percentile.percentile,
                    value=percentile.value.timestamp(),
                )
                for percentile in date_percentile_list
            ]
            return reasoning, percentile_list

        reasoning, percentile_list = await forecast(prompt)
        today = main.datetime.now(timezone.utc).date()
        early = numeric_guards.dates_before_today(percentile_list, today)
        if early:
            logger.warning(f"Guard G4: {early} for {question.page_url}; asking again once.")
            reasoning, percentile_list = await forecast(prompt + numeric_guards.date_reminder(today))
            early = numeric_guards.dates_before_today(percentile_list, today)
            if early:  # kept: some questions can resolve to a past date, and today the draw would be used as is
                logger.warning(f"Guard G4: the re-ask for {question.page_url} kept dates before today: {early}.")
            else:
                logger.warning(f"Guard G4: the re-ask for {question.page_url} gave dates from today on.")
        percentile_list = self._guard_g3(percentile_list, reasoning, question)
        percentile_list = numeric_guards.separate_low_repeats(percentile_list, question)
        prediction = NumericDistribution.from_question(percentile_list, question)
        prediction.get_cdf()  # raises here if unusable: this draw is dropped, not the whole question at pooling
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _pick_forecaster(self) -> GeneralLlm | None:
        if not self._forecasters:
            return None
        llm = self._forecasters[self._next_forecaster % len(self._forecasters)]
        self._next_forecaster += 1
        return llm

    def get_llm(self, purpose="default", guarantee_type=None):  # type: ignore[override]
        if purpose == "default":
            override = _current_forecaster.get()
            if override is not None:
                if guarantee_type == "string_name":
                    return override.model
                return override
        return super().get_llm(purpose, guarantee_type)  # type: ignore[arg-type]

    async def _make_prediction(
        self, question: MetaculusQuestion, research: str
    ) -> ReasonedPrediction[PredictionTypes]:
        forecaster = self._pick_forecaster()
        if forecaster is None:
            prediction = await super()._make_prediction(question, research)
            self._record_draw(question, "default", prediction)
            return prediction
        token = _current_forecaster.set(forecaster)
        try:
            prediction = await super()._make_prediction(question, research)
        finally:
            _current_forecaster.reset(token)
        self._record_draw(question, forecaster.model, prediction)
        prediction.reasoning = f"(Model: {forecaster.model})\n\n{prediction.reasoning}"
        return prediction

    def _record_draw(self, question: MetaculusQuestion, model: str, prediction) -> None:
        # Conditional questions forecast their sub-questions through this method; those are recorded too,
        # under the sub-question's key, and the results files skip conditionals. Keyed by URL and question
        # id (draw_key): a group post's subquestions share one URL.
        self.draws.setdefault(draw_key(question), []).append((model, prediction.prediction_value))


TOURNAMENT_URLS = {
    "tournament": "https://www.metaculus.com/futureeval/",
    "futureeval": "https://www.metaculus.com/futureeval/",
    "minibench": "https://www.metaculus.com/tournament/minibench/",
    "metaculus_cup": "https://www.metaculus.com/tournaments/",
    "test_questions": "https://www.metaculus.com/tournament/bot-testing-area/",
}

# ------------------------------------------------------------------ season operations

# Which tournaments each run mode forecasts. "tournament" (both) is the template's
# mode; the scheduled workflows use "futureeval" and "minibench", one each, so a
# MiniBench burst can't hold up FutureEval's short windows.
TOURNAMENT_MODES: dict[str, tuple[str, ...]] = {
    "tournament": ("futureeval", "minibench"),
    "futureeval": ("futureeval",),
    "minibench": ("minibench",),
    "metaculus_cup": ("metaculus_cup",),
}

# Overrides for forecasting-tools' built-in tournament ids, so a season can start
# before Metaculus's template update moves them (Fall 2026: the first question
# opened Sep 28; the lock moved to the Fall ids on Oct 15).
TOURNAMENT_ID_VARS = {
    "futureeval": "AI_COMPETITION_ID",
    "minibench": "MINIBENCH_ID",
    "metaculus_cup": "METACULUS_CUP_ID",
}
_TOURNAMENT_ID = re.compile(r"[a-z0-9][a-z0-9-]*")


def tournament_id(kind: str) -> int | str:
    """The tournament to forecast for "futureeval", "minibench" or
    "metaculus_cup": its variable if set (a number or a slug), else this season's
    built-in id. Raises ValueError on a malformed value."""
    var = TOURNAMENT_ID_VARS[kind]
    raw = _env(var)
    if raw is None:
        return {
            # As in main.py: the library's CURRENT_AI_COMPETITION_ID is still Fall 2026 in 0.3.8.
            "futureeval": MetaculusClient.FE_SPRING_2027_ID,
            "minibench": MetaculusClient.CURRENT_MINIBENCH_ID,
            "metaculus_cup": MetaculusClient.CURRENT_METACULUS_CUP_ID,
        }[kind]
    if not _TOURNAMENT_ID.fullmatch(raw):
        raise ValueError(f"{var} must be a tournament number or slug (a-z, 0-9, hyphens); got {raw!r}")
    return int(raw) if raw.isdigit() else raw


# Coverage: a question open this long without a forecast from this account has
# missed about 9 runs on a 5-minute schedule; one closing this soon is about to
# be lost. Real questions are open 1.5 hours (Spring 2026) or 3 hours (Summer, Fall).
COVERAGE_AFTER_OPEN = timedelta(minutes=45)
COVERAGE_BEFORE_CLOSE = timedelta(minutes=30)


def coverage_misses(questions: Sequence[MetaculusQuestion], now: datetime) -> list[MetaculusQuestion]:
    """Open questions this account hasn't forecast that should have a forecast by now."""
    misses = []
    for q in questions:
        if q.already_forecasted:
            continue
        opened, closes = _as_utc(q.open_time), _as_utc(q.close_time)
        if (opened is not None and now - opened >= COVERAGE_AFTER_OPEN) or (
            closes is not None and closes - now <= COVERAGE_BEFORE_CLOSE
        ):
            misses.append(q)
    return misses


# A stale FutureEval id (last season's) lists no open questions, so the coverage
# check alone would stay quiet all season. The heartbeat measures time since the
# tournament's latest event, a question opening or closing (a practice question
# opens weeks before the season, so open times alone would alarm before every
# season start). In 2026 the longest such quiet spell before a new question was
# 104 hours (Spring), so 6 days means the id is likely wrong, or the season is over:
# turn the schedules off between seasons. MiniBench's slug doesn't change between
# seasons, and its rounds leave gaps of a week or more, so it isn't checked.
STALE_TOURNAMENT_AFTER = timedelta(days=6)
HEARTBEAT_KINDS = ("futureeval",)


def newest_question_time(client: MetaculusClient, tid: int | str, now: datetime) -> datetime | None:
    """The tournament's latest event before now (a question opening, or closing) among
    its most recently published questions (one page, any status); a future open time
    (an upcoming question) counts as fresh. None if it has no questions."""
    api_filter = ApiFilter(allowed_tournaments=[tid], group_question_mode="unpack_subquestions")
    questions = asyncio.run(client.get_questions_matching_filter(api_filter))
    times = [_as_utc(q.open_time) for q in questions]
    times += [c for c in (_as_utc(q.close_time) for q in questions) if c is not None and c <= now]
    times = [t for t in times if t is not None]
    return max(times) if times else None


def check_coverage(client: MetaculusClient, kinds: Sequence[str], now: datetime) -> list[str]:
    """One alarm line per missed question, per tournament whose listing failed, and
    per checked tournament with no new question for STALE_TOURNAMENT_AFTER."""
    alarms = []
    for kind in kinds:
        tid = tournament_id(kind)
        try:
            questions = client.get_all_open_questions_from_tournament(tid)
        except Exception as exc:
            alarms.append(f"Coverage check couldn't list {kind} ({tid}): {exc.__class__.__name__}")
            continue
        for q in coverage_misses(questions, now):
            alarms.append(
                f"No forecast on {kind} question {q.page_url} "
                f"(opened {_as_utc(q.open_time)}, closes {_as_utc(q.close_time)})"
            )
        if kind in HEARTBEAT_KINDS and not questions:
            try:
                newest = newest_question_time(client, tid, now)
            except Exception as exc:
                alarms.append(f"Couldn't read {kind} ({tid})'s newest question: {exc.__class__.__name__}")
                continue
            if newest is None or now - newest > STALE_TOURNAMENT_AFTER:
                var = TOURNAMENT_ID_VARS[kind]
                alarms.append(
                    f"{kind} tournament {tid} has had no new question for over "
                    f"{STALE_TOURNAMENT_AFTER.days} days (newest opened {newest}); is {var} the current season?"
                )
    return alarms


# Credits: the OpenRouter key's remaining limit, read before forecasting. Amounts
# stay out of the log (Actions logs are public); the status words are enough.
OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"
CREDIT_WARN_SHARE = 0.2
DEFAULT_CREDIT_FLOOR_USD = 5.0


def credit_floor() -> float:
    """CREDIT_FLOOR_USD, or the default. A malformed value falls back to the default
    with an error annotation: a typo there shouldn't stop the bot forecasting."""
    raw = _env("CREDIT_FLOOR_USD")
    if raw is None:
        return DEFAULT_CREDIT_FLOOR_USD
    try:
        value = float(raw)
    except ValueError:
        value = float("nan")
    if not (math.isfinite(value) and value >= 0):
        annotate(
            "error",
            f"CREDIT_FLOOR_USD must be a plain number of dollars, 0 or more (for example 5); "
            f"using {DEFAULT_CREDIT_FLOOR_USD:g}.",
        )
        return DEFAULT_CREDIT_FLOOR_USD
    return value


def fetch_openrouter_key_info(api_key: str) -> dict:
    import requests

    response = requests.get(OPENROUTER_KEY_URL, headers={"Authorization": f"Bearer {api_key}"}, timeout=20)
    response.raise_for_status()
    data = response.json().get("data")
    return data if isinstance(data, dict) else {}


def credit_status(info: dict, floor: float) -> tuple[str, str]:
    """("stop" | "warn" | "ok" | "unknown", a message without amounts)."""
    remaining, limit = info.get("limit_remaining"), info.get("limit")
    if not isinstance(remaining, (int, float)):
        return "unknown", "OpenRouter key reports no spending limit; credit can't be checked from the key."
    if remaining < floor:
        return "stop", "OpenRouter credit is below CREDIT_FLOOR_USD; not forecasting. Top up or raise the key's limit."
    if isinstance(limit, (int, float)) and limit > 0 and remaining < CREDIT_WARN_SHARE * limit:
        return "warn", f"OpenRouter credit is below {CREDIT_WARN_SHARE:.0%} of the key's limit."
    return "ok", "OpenRouter credit is above the warning level."


def check_credit(floor: float) -> tuple[str, str]:
    """Reads the key's status; a failed read is "unknown", never a stop."""
    key = _env("OPENROUTER_API_KEY")
    if key is None:
        return "unknown", "OPENROUTER_API_KEY isn't set; credit not checked."
    try:
        info = fetch_openrouter_key_info(key)
    except Exception as exc:
        return "unknown", f"Couldn't read the OpenRouter key's status ({exc.__class__.__name__}); credit not checked."
    return credit_status(info, floor)


def annotate(level: str, message: str) -> None:
    """A log line plus a GitHub Actions annotation, which shows on the run page."""
    (logger.error if level == "error" else logger.warning)(message)
    escaped = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    print(f"::{level}::{escaped}", flush=True)


MAX_ANNOTATIONS = 8  # GitHub shows 10 error annotations per step; leave room for one from startup


def annotate_all(level: str, messages: Sequence[str]) -> None:
    """Every message in the log; at most MAX_ANNOTATIONS on the run page, then a count."""
    for message in messages[:MAX_ANNOTATIONS]:
        annotate(level, message)
    rest = messages[MAX_ANNOTATIONS:]
    for message in rest:
        (logger.error if level == "error" else logger.warning)(message)
    if rest:
        annotate(level, f"... and {len(rest)} more (see the log)")


def build_bot(publish: bool, forecaster_models: list[str]) -> CkaiBot:
    if _env("PREDICTIONS_PER_QUESTION"):
        predictions = int(_env("PREDICTIONS_PER_QUESTION"))  # type: ignore[arg-type]
        if forecaster_models and predictions % len(forecaster_models):
            logger.warning(
                f"PREDICTIONS_PER_QUESTION={predictions} isn't a multiple of the {len(forecaster_models)} "
                "FORECASTER_MODELS: each question's models get unequal shares, and which model gets more "
                "depends on run order."
            )
    elif forecaster_models:
        # At least 5 predictions, spread evenly across the ensemble.
        n = len(forecaster_models)
        predictions = n * -(-5 // n)
    else:
        predictions = 5
    return CkaiBot(
        research_reports_per_question=1,
        predictions_per_research_report=predictions,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish,
        folder_to_save_reports_to=None if publish else "forecast_reports",
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        llms=llms_from_env() or None,
        forecaster_models=forecaster_models,
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run the CKAI forecasting bot")
    parser.add_argument(
        "--mode",
        choices=[
            "tournament", "futureeval", "minibench", "metaculus_cup", "test_questions", "closed_questions",
            "benchmark_questions",
        ],
        default="tournament",
        help="tournament = FutureEval then MiniBench (the template's mode); futureeval or minibench = one of them",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Forecast without publishing anything to Metaculus",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=None,
        help="test_questions mode only: forecast this many bot-testing-area questions",
    )
    parser.add_argument(
        "--tournaments",
        help="closed_questions mode: comma-separated slugs from " + ", ".join(CLOSED_DRILL_TOURNAMENTS),
    )
    parser.add_argument(
        "--per-type",
        type=int,
        default=None,
        help="closed_questions mode: a seeded sample of up to this many questions of each type (default all)",
    )
    parser.add_argument("--seed", type=int, default=0, help="closed_questions mode: sampling seed")
    parser.add_argument(
        "--results",
        type=Path,
        default=None,
        help="closed_questions and benchmark_questions modes: write one JSON line per question here",
    )
    args = parser.parse_args()
    run_mode: Literal[
        "tournament", "futureeval", "minibench", "metaculus_cup", "test_questions", "closed_questions",
        "benchmark_questions",
    ] = args.mode
    dry_run = args.dry_run or (_env("DRY_RUN") or "").lower() in TRUE_VALUES
    publish = not dry_run
    if args.max_questions is not None and (run_mode != "test_questions" or args.max_questions < 1):
        parser.error("--max-questions needs --mode test_questions and a number of at least 1")
    drill = None
    if run_mode == "closed_questions":
        if publish:
            parser.error("--mode closed_questions is a dry run only: add --dry-run")
        slugs = tuple(s.strip() for s in (args.tournaments or "").split(",") if s.strip())
        try:
            check_drill_slugs(slugs)
        except DrillRefused as exc:
            parser.error(str(exc))
        if args.per_type is not None and args.per_type < 1:
            parser.error("--per-type needs a number of at least 1")
        if args.results is not None and args.results.exists():
            parser.error(f"--results {args.results} exists; runs are never overwritten")
        drill = DrillOptions(slugs, args.per_type, args.seed, args.results)
    elif run_mode == "benchmark_questions":
        if publish:
            parser.error("--mode benchmark_questions is a dry run only: add --dry-run")
        if not uses_claude_cli():
            parser.error("--mode benchmark_questions runs on claude-cli models only (no API spend); set FORECASTER_MODELS")
        researcher = _env("RESEARCHER_MODEL")
        if not (researcher == "no_research" or is_claude_cli(researcher)):
            parser.error("--mode benchmark_questions needs RESEARCHER_MODEL=no_research or a claude-cli model (no AskNews spend)")
        bench_token = _env("METACULUS_BENCHMARK_TOKEN")
        if bench_token and bench_token == _env("METACULUS_TOKEN"):
            # Both load from .env. The bot must read as the bot account (it sees the questions' text but no CP);
            # the granted account's token is for CP snapshots only (backtest/benchmark_32979.py).
            parser.error("METACULUS_TOKEN is the benchmark account's token; the bot reads with its own token only.")
        if args.tournaments or args.per_type is not None:
            parser.error("--tournaments and --per-type need --mode closed_questions")
        if args.results is None:
            parser.error("--mode benchmark_questions needs --results")
        if args.results.exists():
            parser.error(f"--results {args.results} exists; runs are never overwritten")
        try:
            load_benchmark_ids()
        except BenchmarkRefused as exc:
            parser.error(str(exc))
    elif args.tournaments or args.per_type is not None or args.results is not None:
        parser.error("--tournaments, --per-type and --results need --mode closed_questions")
    try:
        effort = reasoning_effort()  # checked even if FORECASTER_MODELS is unset
        wiki_mode = wiki_research_mode()
        max_tokens = forecaster_max_tokens(effort)
        floor = credit_floor()
        tournaments = {kind: tournament_id(kind) for kind in TOURNAMENT_MODES.get(run_mode, ())}
    except ValueError as exc:
        sys.exit(str(exc))
    for kind, tid in tournaments.items():
        source = TOURNAMENT_ID_VARS[kind] if _env(TOURNAMENT_ID_VARS[kind]) else "built-in default"
        logger.info(f"{kind} tournament: {tid} ({source})")
    if effort:
        logger.info(f"Reasoning effort for OpenRouter forecasters: {effort}")
    if max_tokens:
        logger.info(f"Max tokens for OpenRouter forecasters: {max_tokens}")
    if wiki_mode != "off":
        logger.info(f"Wikipedia research: {wiki_mode}")

    if uses_claude_cli():
        try:
            check_claude_cli_config(run_mode, publish)
        except ClaudeCliRefused as exc:
            sys.exit(f"Refused: {exc}")
        if not _env("METACULUS_TOKEN"):
            sys.exit("METACULUS_TOKEN is missing; it's needed to read the questions.")
    else:
        check_environment(strict=True)
        status, message = check_credit(floor)
        if status == "stop":
            annotate("error", message)
            sys.exit(1)
        if status == "warn" or (status == "unknown" and publish):
            annotate("warning", message)  # unknown: the guard is off for this run
        else:
            logger.info(message)
    print_startup_banner(run_mode, will_publish=publish)

    forecaster_models = parse_model_list(_env("FORECASTER_MODELS"))
    if forecaster_models:
        logger.info(f"Forecaster ensemble: {forecaster_models}")
    else:
        logger.info("FORECASTER_MODELS not set; using the template's default model")
    if publish and len(forecaster_models) == 0:
        logger.warning(
            "Publishing with the template's default forecaster. Set FORECASTER_MODELS "
            "to current models before the season starts."
        )

    bot = build_bot(publish, forecaster_models)
    client = MetaculusClient()

    # SIGTERM and SIGHUP (closing the terminal) take the same path as Ctrl-C,
    # so claude processes, which run in their own process groups, get stopped.
    if uses_claude_cli():
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, _interrupt)
    try:
        reports = _run(bot, client, run_mode, args.max_questions, drill, tournaments, args.results)
    except KeyboardInterrupt:
        kill_running_calls()
        raise

    # Alarms fail the run (after everything is posted), so GitHub emails.
    alarms = [f"Research failed, forecast without it: {u}" for u in bot.research_failures]
    if publish and run_mode in ("tournament", "futureeval", "minibench"):
        alarms += check_coverage(client, TOURNAMENT_MODES[run_mode], datetime.now(timezone.utc))
    logger.info(
        f"Research this run: {bot.research_count} questions, {len(bot.research_failures)} failed "
        f"(RESEARCHER_MODEL={_env('RESEARCHER_MODEL') or 'library default'})"
    )
    annotate_all("error", alarms)

    bot.log_report_summary(reports)
    print_run_summary_banner(
        reports,
        will_publish=publish,
        tournament_url=TOURNAMENT_URLS.get(run_mode),
    )
    if alarms:
        sys.exit(1)


def _interrupt(signum, frame) -> None:  # noqa: ARG001
    raise KeyboardInterrupt


def pick_questions(questions: Sequence[MetaculusQuestion], n: int) -> list[MetaculusQuestion]:
    """Up to n questions, taking one of each question type in turn. Skips
    conditional questions, which cost several predictions each."""
    by_type: dict[str, list[MetaculusQuestion]] = {}
    for q in questions:
        if isinstance(q, ConditionalQuestion):
            continue
        by_type.setdefault(type(q).__name__, []).append(q)
    picked: list[MetaculusQuestion] = []
    queues = [list(v) for _, v in sorted(by_type.items())]
    while len(picked) < n and any(queues):
        for queue in queues:
            if queue and len(picked) < n:
                picked.append(queue.pop(0))
    return picked


def _run(
    bot: CkaiBot,
    client: MetaculusClient,
    run_mode: str,
    max_questions: int | None,
    drill: DrillOptions | None = None,
    tournaments: dict[str, int | str] | None = None,
    results: Path | None = None,
) -> list:
    if run_mode == "benchmark_questions":
        if bot.publish_reports_to_metaculus:
            raise BenchmarkRefused("--mode benchmark_questions is a dry run only")
        ids = load_benchmark_ids()
        bot.skip_previously_forecasted_questions = False
        bot.benchmark_ids = ids
        picked = fetch_benchmark_questions(client, ids)
        logger.info(
            "Benchmark dry run: forecasting %d of %d pinned questions: %s",
            len(picked),
            len(ids),
            [(type(q).__name__, q.page_url) for q in picked],
        )
        reports = asyncio.run(bot.forecast_questions(picked, return_exceptions=True))
        if results is not None:
            write_benchmark_results(results, picked, reports, bot.draws)
        return reports
    if run_mode == "closed_questions":
        if drill is None:
            raise DrillRefused("--mode closed_questions needs its options")
        bot.skip_previously_forecasted_questions = False
        bot.closed_drill_slugs = frozenset(drill.slugs)
        questions = fetch_closed_drill_questions(client, drill.slugs)
        picked = sample_per_type(questions, drill.per_type, drill.seed)
        logger.info(
            "Closed-question drill: forecasting %d of %d questions: %s",
            len(picked),
            len(questions),
            [(type(q).__name__, q.page_url) for q in picked],
        )
        reports = asyncio.run(bot.forecast_questions(picked, return_exceptions=True))
        if drill.results is not None:
            write_drill_results(drill.results, picked, reports, bot.draws)
        return reports
    if run_mode in TOURNAMENT_MODES:
        ids = tournaments if tournaments is not None else {k: tournament_id(k) for k in TOURNAMENT_MODES[run_mode]}
        if run_mode == "metaculus_cup":
            bot.skip_previously_forecasted_questions = False
        reports = []
        for kind in TOURNAMENT_MODES[run_mode]:
            reports += asyncio.run(bot.forecast_on_tournament(ids[kind], return_exceptions=True))
    elif max_questions is not None:
        bot.skip_previously_forecasted_questions = False
        # Fetched outside asyncio.run: the client runs its own event loop.
        questions = client.get_all_open_questions_from_tournament("bot-testing-area")
        picked = pick_questions(questions, max_questions)
        logger.info(
            "Forecasting %d of %d bot-testing-area questions: %s",
            len(picked),
            len(questions),
            [(type(q).__name__, q.page_url) for q in picked],
        )
        reports = asyncio.run(bot.forecast_questions(picked, return_exceptions=True))
    else:
        bot.skip_previously_forecasted_questions = False
        reports = asyncio.run(
            bot.forecast_on_tournament("bot-testing-area", return_exceptions=True)
        )
    return reports


if __name__ == "__main__":
    main()
