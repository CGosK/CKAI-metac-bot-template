# CKAI forecasting bot

This fork runs `ckai_bot.py`, a thin layer on Metaculus's template bot (`main.py` is left as Metaculus ships it, so each season's template update merges cleanly). It adds:

- **Model ensemble:** set the `FORECASTER_MODELS` variable to a comma-separated list of models. Each question's predictions are spread evenly across them, aggregated the template's usual way, and every rationale in the posted comment is labelled with its model.
- **Binary pooling:** `BINARY_POOL` picks how a binary question's draws become one forecast: `median` (default, the library's pooling) or `logodds` (the mean of the draws' log-odds, each clipped to 1-99%; `pooling.py`). Multiple-choice and numeric pooling stay the library's. `logodds` is off until a backtest supports it: `uv run python -m backtest.explore_pooling <batch>` (or `--across <batch>,<batch>` for an ensemble) rescores saved batches with no model calls.
- **Every draw kept:** the closed-question drill's and the benchmark dry run's results files list each draw's model and full forecast under `draws`, so pooling and per-model weighting can be rescored later without new model calls.
- **Models from settings, not code:** `FORECASTER_MODELS`, `RESEARCHER_MODEL`, `SUMMARIZER_MODEL`, `PARSER_MODEL` and `PREDICTIONS_PER_QUESTION`. Anything unset falls back to the template's defaults, which are old models, so set all of them.
- **Reasoning effort:** `REASONING_EFFORT` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`; `max` is sent to OpenRouter as `xhigh`) is sent with every call to an `openrouter/` forecaster. Other providers, the helper models and `claude-cli/` models are left at their defaults. With it set, no custom temperature is sent and calls get a 10-minute timeout. On Metaculus's model leaderboard (November 2026), the "High" version of a model scored above the standard version in 12 of 13 pairs; the exception, GPT-5, was level. Two related pairs went the other way: GPT-5.5 High vs Instant, and Qwen3 Max Thinking vs Qwen 3 Max.
- **Output cap:** `FORECASTER_MAX_TOKENS` caps each `openrouter/` forecaster call's output, thinking included. It defaults to 32000 when `REASONING_EFFORT` is `low`, `medium` or `high`; otherwise nothing is sent unless it is set. OpenRouter gives Claude models a thinking budget of a share of this cap (80% at `high`), so the bot refuses caps that would leave under 4,000 tokens for the answer. Each forecaster call logs its duration and token use, and a warning if the answer was cut off at the cap.
- **Dry run:** `--dry-run` (or `DRY_RUN=true`) forecasts without posting anything and saves the reports to `forecast_reports/`. The Test Bot workflow is a dry run unless you untick the box.
- **Schedules off:** the FutureEval, MiniBench and Metaculus Cup workflows run only by hand until you uncomment their schedules for the season.
- **One tournament per workflow:** `--mode futureeval` and `--mode minibench` each forecast one tournament (`--mode tournament` still does both). The two workflows have their own concurrency groups, so a MiniBench burst can't hold up FutureEval's short windows (real questions are open 1.5 to 3 hours). Their schedules, once uncommented, run every 5 minutes; jobs time out after 40 minutes.
- **Tournament ids from settings:** `AI_COMPETITION_ID`, `MINIBENCH_ID` and `METACULUS_CUP_ID` (a number or a slug) override the built-in ids (FutureEval: this season's, Spring 2027, 33232; the others: the pinned `forecasting-tools`), so a season can start before Metaculus's template update. Unset, the built-in ids apply.
- **MiniBench research:** `MINIBENCH_RESEARCHER_MODEL` and `MINIBENCH_WIKI_RESEARCH`, if set, replace `RESEARCHER_MODEL` and `WIKI_RESEARCH` in the MiniBench workflow only (for example, to keep AskNews's monthly quota for FutureEval).
- **Alarms fail the run:** after posting, a published FutureEval or MiniBench run lists its tournament's open questions and fails if one has gone 45 minutes without a forecast or closes within 30 minutes without one. A FutureEval run with nothing open also fails if nothing in the tournament has opened or closed for 6 days (2026's longest quiet spell was about 4.4 days), which catches a stale tournament id; turn the schedules off between seasons, or this fails every run. A question whose research raised (AskNews out of quota, for example) also fails the run. GitHub emails on failed runs. Before forecasting, the bot reads the OpenRouter key's remaining limit: below `CREDIT_FLOOR_USD` (default 5) it stops; below 20% of the limit it warns. This needs a spending limit on the key (set it to the credit grant in OpenRouter's key settings); without one, published runs show a warning that the guard is off. The log shows status words, not amounts.
- **Kill switch:** `gh workflow disable "Forecast on new AI tournament questions"` (or `"Forecast on MiniBench questions"`) stops a schedule at once.
- **Weekly audit:** `uv run --group integrations python -m backtest.audit --fetch` reads the FutureEval and MiniBench questions of the last 60 days with the bot's token and reports coverage (questions closed without a forecast), scores by question family and type, binary calibration, the worst questions, cost per question and the forecasting workflows' state (GitHub turns off scheduled workflows in a public repo after 60 days without activity). Read-only.
- **Offline tests:** `uv run --with pytest python -m pytest tests -q` runs the bot on stand-in models and local questions of every type. No keys needed, nothing is called or posted.

## Setup (GitHub Actions)

1. **Secrets** (Settings → Secrets and variables → Actions → Secrets): `METACULUS_TOKEN` from your Metaculus bot account, and `OPENROUTER_API_KEY` from the Metaculus credits form or your own OpenRouter account. AskNews is free for registered bot makers: add `ASKNEWS_API_KEY` (or the older `ASKNEWS_CLIENT_ID` + `ASKNEWS_SECRET` pair) and set the `RESEARCHER_MODEL` variable to `asknews/news-summaries`. Sign-up steps are on Metaculus's resources page; renew each season.
2. **Variables** (same page → Variables): `FORECASTER_MODELS`, for example one current model each from Anthropic, OpenAI and Google, written as `openrouter/<provider>/<model>` and comma-separated. Pick models your credits cover.
3. **Enable Actions** on the Actions tab.
4. **Dry run:** Actions → Test Bot → Run workflow, leaving "Dry run" ticked. Set "max questions" (for example 2) to keep a first run with new models or `REASONING_EFFORT` small. Download the `forecast-reports` artifact to read what it would have posted.
5. **Live test:** run Test Bot again with "Dry run" unticked. It posts to Metaculus's unscored bot-testing area.
6. **Season start:** set `AI_COMPETITION_ID` (and `MINIBENCH_ID` if MiniBench's slug changes) to the new season's tournament, or merge Metaculus's template update for it first: without either, the bot targets the last built-in season (`tournament_id` in `ckai_bot.py`). Then uncomment the schedules in `.github/workflows/run_bot_on_tournament.yaml` and `run_bot_on_minibench.yaml`.

Tournament rule: you may not run the bot on open or upcoming tournament questions, look at its output and then change the bot. Iterate on the bot-testing area or closed questions instead.

## Local development on a Claude subscription

While building, the bot can run its model calls through headless Claude Code on your own Claude subscription instead of an API key. Name models `claude-cli/<full model id>` in a local `.env` (gitignored), for example:

```
METACULUS_TOKEN=...
RKIT_PATH=<path to the research kit that holds rkit/>
FORECASTER_MODELS=claude-cli/claude-opus-5-5,claude-cli/claude-sonnet-5-5
RESEARCHER_MODEL=claude-cli/claude-sonnet-5-5
SUMMARIZER_MODEL=claude-cli/claude-haiku-5-5
PARSER_MODEL=claude-cli/claude-haiku-5-5
```

Then: `uv run python ckai_bot.py --mode test_questions --dry-run --max-questions 3`

- Every call goes through rkit's runner (`claude_cli_llm.py`): a clean environment, the personal Claude config, and a usage guard that pauses before extra usage would be used. Without rkit the backend refuses to run.
- Research gets only WebSearch and WebFetch. Forecasting, summarising and parsing get no tools.
- To use the live bot's research instead, set `RESEARCHER_MODEL=asknews/news-summaries` and `ASKNEWS_API_KEY` (or `ASKNEWS_CLIENT_ID` + `ASKNEWS_SECRET`) in `.env`. Calls count against your free AskNews quota. AskNews's deep-research presets are refused here, because they run a model on AskNews's servers.
- It refuses to run in CI, to publish, outside the bot-testing area, or unless every LLM setting is a `claude-cli/` model (research may also be `no_research` or `asknews/news-summaries`), so no library default slips in.
- Call logs go to `~/.cache/ckai-bot-runs/`.

This is for development dry runs only. The live bot uses API keys.

---

# Simple Metaculus forecasting bot
This repository contains a simple bot meant to get you started with creating your own bot for the AI Forecasting Tournament. Go to https://www.metaculus.com/futureeval/participate/ for more info and tournament rules (and then go to the  "Getting Started" section of our [resources](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#want-to-join-the-ai-forecasting-benchmark) page).

**Brand new to this?** You can get a working bot running in about 5 minutes without writing a single line of code — just fork this repo, paste two API keys into GitHub, and click "Run workflow". See **[Quick start](#quick-start--fork-and-use-github-actions)** below.

In this project are 2 files:
- **main.py**: Our recommended template option that uses the [forecasting-tools](https://github.com/Metaculus/forecasting-tools) package to handle a lot of stuff in the background for you (such as API calls). We will update the package, thus allowing you to gain new features with minimal changes to your code.
- **main_with_no_framework.py**: A copy of main.py but implemented with minimal dependencies. Useful if you want a more custom approach.

> **Want a stronger starting point than this template?** This repo is deliberately simple. Several community bots that have out-performed it in past tournaments are open source, and you can fork one of those instead. See the **[Open Source Bots](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#open-source-bots)** section of the resources page — each entry links to the bot's repo and shows where it placed. The setup below (API keys, GitHub Actions) largely carries over since most of them are built on this template or the same `forecasting-tools` package.


Join the conversation about bot creation, get support, and follow updates on the [Metaculus Discord](https://discord.com/invite/NJgCC2nDfh) 'build a forecasting bot' channel.

## 30min Video Tutorial
This tutorial shows you how to set up our template bot so you can start forecasting in the tournament.

[![Watch the tutorial](https://cdn.loom.com/sessions/thumbnails/fc3c1a643b984a15b510647d8f760685-42b452e1ab7d2afa-full-play.gif)](https://www.loom.com/share/fc3c1a643b984a15b510647d8f760685?sid=29b502e0-cf64-421e-82c0-3a78451159ed)

If you run into trouble, reach out to support@metaculus.com


## Quick start -> Fork and use Github Actions
The easiest way to use this repo is to fork it, paste in two API keys, and click "Run workflow". After that, the bot will keep forecasting on new questions automatically every 20 minutes — no local setup needed.

1) **Fork the repository**: go to the [repository](https://github.com/Metaculus/metac-bot-template) and click **Fork** in the top right.
2) **Add your two API keys as repository secrets**: in your fork, go to `Settings → Secrets and variables → Actions → New repository secret`. Add these two (names must match exactly, all caps):
   - **`METACULUS_TOKEN`** — create one at https://www.metaculus.com/futureeval/participate/ (see the [resources page](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#creating-your-bot-account-and-metaculus-token) if you get stuck).
   - **`OPENROUTER_API_KEY`** — make your own key on [OpenRouter](https://openrouter.ai/). Metaculus supports non-commercial bots with a proven track record (e.g. a top 5% MiniBench ranking) with LLM credit grants each season via [this form](https://forms.gle/aQdYMq9Pisrf1v7d8) (while budget remains). You can also use `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `PERPLEXITY_API_KEY`, `ASKNEWS_SECRET`, etc. — these all work out of the box if you set them.
3) **Enable Actions**: click the `Actions` tab, then click `I understand my workflows, go ahead and enable them`.
4) **Run the test workflow to confirm everything works**: go to `Actions → Test Bot → Run workflow → Run workflow` (green button). This forecasts on whatever's currently open in the [bot-testing-area tournament](https://www.metaculus.com/tournament/bot-testing-area/) so you can verify your setup posts forecasts to Metaculus end-to-end. Once the run finishes (~3–5 min), [switch to your bot account](#seeing-your-bots-forecasts) on Metaculus to check that the forecasts landed. They won't show up on your human account.
5) **You're done! (and participation form)**: The `Forecast on new AI tournament questions` workflow is already enabled and will run every 20 minutes, picking up any new tournament questions and skipping ones it has already forecast on. Before you start submitting forecasts, all participants are required to fill out the first section of our [participation](https://forms.gle/aQdYMq9Pisrf1v7d8) form each season. There are only 3 required questions, so it should be pretty quick. This form is used to help us learn about the demographics and motivations of our community in FutureEval, amplify individual projects/research, and also to collect applications for LLM credits.

To pause your bot, go to `Actions → Forecast on new AI tournament questions → ... (top right) → Disable workflow`.

### Seeing your bot's forecasts
Your bot's forecasts belong to the bot account, so they won't show up under your own predictions. To see them:
1. Log in to Metaculus with your human account.
2. Click your username (top right) and go to `Settings → My Forecasting Bots`.
3. Click `Switch to bot account` next to your bot.
4. Open a question your bot forecasted on. The end of each run's log (in GitHub Actions or your terminal) links to every question it forecasted. The bot's forecast is on the graph, and its reasoning is in the `Private` comments tab.

See the [resources page](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#how-to-view-your-bots-comments-and-forecasts) for more details.

### Testing your changes against the GitHub Actions workflow
You can run any workflow against any branch — no need to merge to `main` first, and no need to fork if you have push access to this repo.

1. Push your branch to GitHub: `git push origin <your-branch>`.
2. In the repo's Actions tab, pick the workflow you want to run (e.g. `Test Bot`) and click **Run workflow** (top right).
3. Use the **"Use workflow from"** dropdown to select your branch instead of `main`, then click the green **Run workflow** button.

The runner checks out your branch and uses the repo's existing secrets — those are scoped to the repo, not the branch, so they work for any branch in the same repo. This works for all three workflows.

## API Keys
Instructions for getting your METACULUS_TOKEN, OPENROUTER_API_KEY, or optional search provider API keys (AskNews, Exa, Perplexity, etc) are listed on the "Getting Started" section of the [resources](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#want-to-join-the-ai-forecasting-benchmark) page.

## Changing the Github automation
To run a different script under the same workflows, edit the `uv run python main.py` line in the appropriate file under `.github/workflows/` and replace `main.py` with your script. The workflows that exist:
- `test_bot.yaml` — manual-trigger smoke test against the bot-testing-area tournament.
- `run_bot_on_tournament.yaml` — every 20 min on the live AIB tournament + MiniBench.
- `run_bot_on_metaculus_cup.yaml` — every 2 days on the Metaculus Cup.

**To run `main_with_no_framework.py` via GitHub Actions instead of `main.py`:** open the workflow file you want and change `uv run python main.py` to `uv run python main_with_no_framework.py`. That's the only change required.

## Editing in GitHub UI
Remember that you can edit a bot non locally by clicking on a file in Github, and then clicking the 'Edit this file' button. Whether you develop locally or not, when making edits, attempt to do things that you think others have not tried, as this will help further innovation in the field more than doing something that has already been done. Feel free to ask about what has or has not been tried in the Discord, see [other bot's self-descriptions](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#what-are-other-bots-doing), or read bot's [open source code](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#open-source-bots). Remember you don't have to build on this template at all — forking one of the higher-ranked [open source bots](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#open-source-bots) is a perfectly good way to start.

## Run/Edit the bot locally
Local development is optional — most new users can run the bot entirely from GitHub Actions (see [Quick start](#quick-start--fork-and-use-github-actions)). Set up locally only if you want faster iteration on your prompts/code.

### 1. Clone the repository
```bash
git clone https://github.com/Metaculus/metac-bot-template.git
cd metac-bot-template
```
If you've already forked the repo, replace the URL with your fork's URL (copy it from your fork's page in the browser).

### 2. Install uv
This project uses [uv](https://docs.astral.sh/uv/) to manage Python and dependencies. Install it with uv's [install docs](https://docs.astral.sh/uv/getting-started/installation/) (works on macOS, Linux, and Windows).

Confirm it is on your `PATH`:
```bash
uv --version
```

You don't need to install Python separately: if you don't have Python 3.11, 3.12 or 3.13, uv downloads one in the next step. Python 3.14 isn't supported yet because `forecasting-tools` relies on `nest_asyncio`, which breaks on 3.14.

### 3. Install dependencies
From inside the cloned repository:
```bash
uv sync
```
This creates a virtualenv in `.venv` inside the project, so most editors pick it up automatically.

### 4. Set your API keys
Copy the template and fill in your real keys:
```bash
cp .env.template .env
```
Then open `.env` in any text editor and replace each `REPLACE_ME` with your real key. At minimum you need `METACULUS_TOKEN` and one LLM key (`OPENROUTER_API_KEY` is recommended). See the comments inside `.env.template` for where to get each one.

### 5. Run the bot
**First run — smoke-test against the [bot-testing-area tournament](https://www.metaculus.com/tournament/bot-testing-area/):**
```bash
uv run python main.py --mode test_questions
```
You'll see a one-line startup banner, forecasting progress logs, then a `🎉 Bot submitted N forecast(s)` banner with direct links to each forecast on Metaculus. To see the bot's forecast on those pages, [switch to your bot account](#seeing-your-bots-forecasts).

**Forecast on live AIB tournament + MiniBench:**
```bash
uv run python main.py --mode tournament
```

**Forecast on the Metaculus Cup:**
```bash
uv run python main.py --mode metaculus_cup
```

**Run the no-framework reference implementation instead:**
```bash
uv run python main_with_no_framework.py
```
This file has no `--mode` flag; it's controlled by the constants at the top of the file (`SUBMIT_PREDICTION`, `USE_EXAMPLE_QUESTIONS`, `TOURNAMENT_ID`, etc.). Flip `USE_EXAMPLE_QUESTIONS = True` to point it at the bot-testing-area tournament instead of the live AIB.

To stop publishing forecasts (dry-run mode):
- `main.py`: set `publish_reports_to_metaculus=False` in the `SpringTemplateBot2027(...)` constructor near the bottom.
- `main_with_no_framework.py`: set `SUBMIT_PREDICTION = False` at the top.

## Reviewing how your bot did

Once your questions start resolving, the community-member-maintained optional
[bot-review](https://github.com/LouisP96/metaculus-bot-review) integration scores them and
helps to diagnose any reasoning errors.

```bash
uv run --group integrations bot-review review --resolved-since 30
```

A weekly workflow and a Claude Code skill come with it. See the
[integrations README](integrations/README.md#bot-review).

## Example usage of /news and /deepnews:
If you are using AskNews, here is some useful example code.
```python
from asknews_sdk import AsyncAskNewsSDK
import asyncio

"""
More information available here:
https://docs.asknews.app/en/news
https://docs.asknews.app/en/deepnews

Installation:
pip install asknews
"""

client_id = ""
client_secret = ""

ask = AsyncAskNewsSDK(
    client_id=client_id,
    client_secret=client_secret,
    scopes=["chat", "news", "stories", "analytics"],
)

# /news endpoint example
async def search_news(query):

  hot_response = await ask.news.search_news(
      query=query, # your natural language query
      n_articles=5, # control the number of articles to include in the context
      return_type="both",
      strategy="latest news" # enforces looking at the latest news only
  )

  print(hot_response.as_string)

  # get context from the "historical" database that contains a news archive going back to 2023
  historical_response = await ask.news.search_news(
      query=query,
      n_articles=10,
      return_type="both",
      strategy="news knowledge" # looks for relevant news within the past 60 days
  )

  print(historical_response.as_string)

# /deepnews endpoint example:
async def deep_research(
    query, sources, model, search_depth=2, max_depth=2
):

    response = await ask.chat.get_deep_news(
        messages=[{"role": "user", "content": query}],
        search_depth=search_depth,
        max_depth=max_depth,
        sources=sources,
        stream=False,
        return_sources=False,
        model=model,
        inline_citations="numbered"
    )

    print(response)


if __name__ == "__main__":
    query = "What is the TAM of the global market for electric vehicles in 2025? With your final report, please report the TAM in USD using the tags <TAM> ... </TAM>"

    sources = ["asknews"]
    model = "deepseek-basic"
    search_depth = 2
    max_depth = 2
    asyncio.run(
        deep_research(
            query, sources, model, search_depth, max_depth
        )
    )

    asyncio.run(search_news(query))
```

Some tips for DeepNews:

You will get tags in your response, including:

<think> </think>
<asknews_search> </asknews_search>
<final_response> </final_response>

These tags are likely useful for extracting the pieces that you need for your pipeline. For example, if you don't want to include all the thinking/searching, you could just extract <final_response> </final_response>


## Integrations

The **[integrations/](integrations/)** folder contains example scripts that integrate third-party tools with the bot template:
- **[LightningRod SDK](integrations/README.md#lightningrod-sdk)**: generates forecasting questions from news, to benchmark or train on.
- **[Bot Review](integrations/README.md#bot-review)**: scores your bot's resolved forecasts and shows its reasoning.
- **[Keenable](integrations/README.md#keenable)**: web search researcher that works without an API key.

See the [integrations README](integrations/README.md) for setup and how to add your own.

## Ideas for bot improvements
You can find some ideas of what you can do to improve this template by taking a look at what other bots have done [here](https://www.metaculus.com/notebooks/43497/what-are-other-bots-doing/). You can also look at research done by Metaculus and the field in the [research section](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#research-reports-and-overview-of-the-field) of the bot resources page. Asking an LLM to read through everything and give ideas may be a decent place to start. Please try to do something new, or something that is a spinoff (or better implementation) of what others have done. We don't want to test the same idea multiple times.

If you want to build an agentic bot (one that gets tools and decides its own research), see [docs/agentic_bot_spec.md](docs/agentic_bot_spec.md) for a suggested spec based on the agentic bots Metaculus runs.
