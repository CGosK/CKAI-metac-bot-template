"""
Question families in the live tournaments (Dec 1 follow-up to round 10; Chris: "what would nate silver be doing
to train this model? that's my north star"). No model calls, no network.

    uv run python -m backtest.families

Sorts the 841 questions in the Nov 27 snapshot (backtest/data/closed-2026-11-27.json: Spring AIB, Summer and
Fall FutureEval 2026, all types) into families by title rules, then counts them by season, type and whether a
data-plus-statistics base model fits (the way a quantitative forecaster would start: a data feed and a model of
how the quantity moves, with the language model adjusting). Titles only: the snapshot has no criteria text.

Families (first matching rule wins, in this order; OVERRIDES fixes titles the rules misread):
- polls: approval, favourability, poll averages and leads, public-opinion shares (base model: the polling
  average and its historical drift and error);
- elections: vote shares, turnout, seats, margins, winners, referendums, government formation (polling average
  plus historical polling error, as election models do);
- corporate: company-reported figures (earnings, revenue, EPS, deliveries, subscribers, guidance, filings)
  (consensus estimate plus the historical surprise distribution);
- markets: prices, rates, yields, indices, exchange rates, market caps, volatility (the series' own history:
  random walk with empirical volatility);
- macro: official statistics releases (jobs, unemployment, inflation, GDP, trade, housing, sentiment
  surveys) (history plus consensus where it exists);
- series_other: other regularly published measurements (travel counts, water levels, drought, weather and
  climate, disease surveillance and wastewater, energy, platform metrics) (the series' history and seasonality);
- counts: how many discrete events in a period from a tracker or list (launches, shootings, executions, cases,
  orders, confirmations) (a Poisson-type base rate from the tracker's history);
- ai_tech: AI models, leaderboards, benchmarks, papers, computing (partly series: leaderboard ranks);
- culture_sports: box office, reviews, charts, awards, sports results;
- events: whether or when a specific political, legal, diplomatic, corporate or other event happens (base
  rates are weak; the language model's research and judgement carry it);
- other.
Base model fits ("quant"): polls, elections, corporate, markets, macro, series_other, counts. Partly: ai_tech,
culture_sports. No: events, other.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

from backtest import round5

SNAPSHOT = round5.DATA / "closed-2026-11-27.json"
OUT = round5.OUT

QUANT = ("polls", "elections", "corporate", "markets", "macro", "series_other", "counts")
PARTLY = ("ai_tech", "culture_sports")

RULES: list[tuple[str, str]] = [
    ("polls", r"approval rating|favou?rability|generic ballot|poll(ing)? average|moving average percent|"
              r"sonntagsfrage|race polling|polling on|in the polls|percent of americans|% of americans|"
              r"net approval"),
    ("elections", r"vote share|share of the vote|percentage of (the )?votes?|% of the vote|of votes will|"
                  r"voter turnout|\bturnout\b|seats|win the most|which (party|list|candidate|government) will|"
                  r"who will win|\bwin\b.*\b(election|presidential|primary|runoff|race|by-election)|"
                  r"\bmargin\b|first round|gallagher|government will form|receive .* (votes|of the vote)|"
                  r"referendum to|support .* referendum|exhausted ballots|none of these candidates|"
                  r"highest vote rule|voteshare|\brunoff\b|result of the .*primary|abstention"),
    ("corporate", r"\beps\b|earnings|revenue|revenues|deliveries|subscribers|guidance|13f|operating income|"
                  r"net income|net bookings|gross margin|vehicle production|deliver in q|report for q[1-4]"),
    ("markets", r"price of|stock price|share price|close price|exchange rate|spot exchange|\bvix\b|\bvvix\b|"
                r"treasury yield|treasury bond|\byield\b|mortgage|market cap|most valuable|trillion dollar compan|"
                r"s&p 500|nasdaq|dow jones|bitcoin|ethereum|crude|brent|\bwti\b|\bgold\b|\bsilver\b|copper|"
                r"futures|nob spread|bull-bear spread|yield spread|credit spread|adjusted spread|\bnvda\b|"
                r"vs [a-z]{2} in q|ust 10y|aaii|jackpot|sulphur|commodity|policy rate|bank rate|interest rate|"
                r"fed funds|federal funds|selic|copom|target rate|\becb\b|rate decision|basis points|"
                r"index value|watchcharts|market indexes|per sack|per barrel|stock returns|price returns"),
    ("macro", r"jobs will the u\.?s\.? economy add|nonfarm|payroll|unemployment|jobless|inflation|\bcpi\b|"
              r"\bpce\b|\bgdp\b|trade balance|housing starts|building permits|home price|home sales|"
              r"case-shiller|business climate|\bifo\b|consumer sentiment|retail sales|industrial production|"
              r"hourly earnings|\bneets?\b|\bpmi\b|economy watchers|average tariff"),
    ("series_other", r"\btsa\b|passenger|visitors|visitor arrivals|water level|river level|\blake\b|elevation|"
                     r"drought|\bdry\b|temperature|warmest|el ni[nñ]o|co2|carbon dioxide|wastewater|influenza|"
                     r"\bflu\b|measles|cyclosporiasis|cases of|hospitali[sz]ations|burnt area|forest fire|"
                     r"hash rate|mpox|ebola|gas price|diesel|gasoline|spark spread|electricity|token usage|"
                     r"openrouter|daily likers|population served|bluesky|container volume|port of|traffic|"
                     r"strategic petroleum|barrels|drilling rigs|rig count|violent-crime|crime trend|"
                     r"ridership|license plate readers|geopolitical risk index|onset week|epidemiological|"
                     r"layoffs|trueup|job openings|flash appeal|requirements of the|cyber monday|"
                     r"online spending|earthquake|happiness report|corruption perceptions|christmas price index|"
                     r"named storms|hurricane|migrant deaths|total spending"),
    ("counts", r"^how many|number of"),
    ("ai_tech", r"\bai\b|arena|llm|model release|gpt|claude|gemini|grok|openai|anthropic|deepseek|"
                r"benchmark|arxiv|top500|exascale|superintelligence|artificial analysis|spacex|launch|"
                r"starship|robotaxi|waymo|tesla|\btpu\b|ai leaderboard|lm arena"),
    ("culture_sports", r"box office|\bgross\b|opening weekend|metascore|metacritic|netflix|christmas number one|"
                       r"\bfilm\b|movie|album|song|grammy|oscar|award|person of the year|pantone|world cup|"
                       r"championship|grand prix|\bf1\b|ufc|fight|darts|chess|nhl|nba|nfl|olympic|"
                       r"commonwealth games|medals|world records|wsop|manager for|weigh-off|pumpkin|marathon|"
                       r"\bmatch\b|tournament|league|season|\batp\b|ranking points|ncaa|march madness|"
                       r"rotten tomatoes|festival|espy|billboard"),
    ("events", r"^will |^when will|^which will occur|^what will happen next|^who will|^which |"
               r"^before .*, will |^on .*, will |^at .*, will |^what will be the (outcome|status|legal status)|"
               r"^in what month"),
]

# Titles the rules misread, by question id (documented in the output).
OVERRIDES: dict[int, str] = {}


def classify(title: str) -> str:
    t = title.lower()
    for family, pattern in RULES:
        if re.search(pattern, t):
            return family
    return "other"


def load() -> list[dict]:
    d = json.loads(SNAPSHOT.read_text())
    out = []
    for q in d["questions"]:
        x = q["data"]
        qid = x["id_of_question"]
        fam = OVERRIDES.get(qid) or classify(x["question_text"])
        out.append({"id": qid, "post_id": x["id_of_post"], "season": q["tournament"], "type": q["kind"],
                    "title": x["question_text"], "family": fam, "overridden": qid in OVERRIDES})
    return out


def tier(family: str) -> str:
    return "quant" if family in QUANT else "partly" if family in PARTLY else "no"


def template_key(title: str) -> str:
    """A title with dates, numbers and month names removed: questions sharing it recur (same template)."""
    t = title.lower()
    t = re.sub(r"\b(january|february|march|april|may|june|july|august|september|october|november|december|"
               r"q[1-4]|h[12]|fy\d+|\d{4}|\d+(st|nd|rd|th)?)\b", " ", t)
    t = re.sub(r"[\d$%.,:;?!()'\"’-]+", " ", t)
    return " ".join(t.split())


def summarise(qs: list[dict]) -> dict:
    seasons = sorted({q["season"] for q in qs})
    fams = [f for f, _ in RULES] + ["other"]
    table = {}
    for f in fams:
        row = {s: sum(1 for q in qs if q["season"] == s and q["family"] == f) for s in seasons}
        row["all"] = sum(row.values())
        row["by_type_fall"] = dict(Counter(q["type"] for q in qs if q["family"] == f
                                          and q["season"] == "fall-futureeval-2026"))
        table[f] = row
    share = {}
    for s in seasons + ["all"]:
        sub = [q for q in qs if s == "all" or q["season"] == s]
        c = Counter(tier(q["family"]) for q in sub)
        share[s] = {"n": len(sub), **{k: c[k] for k in ("quant", "partly", "no")},
                    "quant_share": c["quant"] / len(sub)}
    by_type = {}
    for t in sorted({q["type"] for q in qs}):
        sub = [q for q in qs if q["type"] == t]
        by_type[t] = {"n": len(sub), "quant": sum(tier(q["family"]) == "quant" for q in sub)}
    keys = defaultdict(list)
    for q in qs:
        keys[(q["family"], template_key(q["title"]))].append(q)
    recurring = sorted(((k, v) for k, v in keys.items() if len(v) >= 3 and len({q["season"] for q in v}) >= 1),
                       key=lambda kv: -len(kv[1]))
    return {"snapshot": SNAPSHOT.name, "questions": len(qs), "families": table, "tiers": share,
            "quant_by_type": by_type, "overrides": len(OVERRIDES),
            "recurring_templates": [{"family": k[0], "template": k[1], "n": len(v),
                                     "seasons": sorted({q["season"] for q in v}),
                                     "example": v[0]["title"]} for k, v in recurring[:40]]}


def main() -> None:
    qs = load()
    result = summarise(qs)
    OUT.mkdir(exist_ok=True)
    (OUT / "families.json").write_text(json.dumps({**result, "labels": qs}, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "recurring_templates"}, indent=1))
    print(f"wrote {OUT / 'families.json'}")


if __name__ == "__main__":
    main()
