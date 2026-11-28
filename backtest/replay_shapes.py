"""R0: replay real Metaculus question shapes through the numeric and multiple-choice
guards. No model calls. Plan: benchmarks/PLAN-before-dec5.md.

    uv run python -m backtest.replay_shapes fetch     # closed + resolved questions, saved locally
    uv run python -m backtest.replay_shapes replay    # guards on every shape, report to backtest/out/

fetch saves every closed or resolved question in the closed-question drill's
tournaments (ckai_bot.CLOSED_DRILL_TOURNAMENTS) to backtest/data/closed-<date>.json
(gitignored). replay writes synthetic forecaster texts for each real numeric and
discrete question (several number formats, three positions in the range) and checks:
- G2 on the correct parse: a flag there is a false alarm that costs an honest
  forecast a re-parse, or the forecast itself;
- G2 on a slipped parse (a magnitude word dropped, a percent read as a fraction, a
  number copied without the unit's magnitude): a miss there is a slip that gets
  through, unless the library rejects it;
- the library's acceptance of the correct parse.
For each multiple-choice question it varies the real option names and the sum and
records whether G1 passes, rescales or raises, against what each variant should do.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA = ROOT / "backtest" / "data"
OUT = ROOT / "backtest" / "out"

LEVELS = [10, 20, 40, 60, 80, 90]
POSITIONS = {
    "central": [0.30, 0.38, 0.46, 0.54, 0.62, 0.70],
    "low": [0.002, 0.005, 0.01, 0.02, 0.035, 0.05],
    "high": [0.95, 0.965, 0.98, 0.99, 0.995, 0.998],
}
MAGNITUDES = [(1e12, "trillion", "T"), (1e9, "billion", "B"), (1e6, "million", "M"), (1e3, "thousand", "K")]


# ---- fetch -----------------------------------------------------------------------


def fetch(tries: int = 4, pause: float = 60.0) -> Path:
    import ckai_bot
    from forecasting_tools import MetaculusClient
    from forecasting_tools.helpers.metaculus_client import ApiFilter

    client = MetaculusClient()
    rows, counts = [], {}
    for slug, tid in ckai_bot.CLOSED_DRILL_TOURNAMENTS.items():
        api_filter = ApiFilter(
            allowed_tournaments=[tid],
            allowed_statuses=["closed", "resolved"],
            group_question_mode="unpack_subquestions",
        )
        for attempt in range(tries):
            try:
                questions = asyncio.run(
                    client.get_questions_matching_filter(
                        api_filter, num_questions=10_000, error_if_question_target_missed=False
                    )
                )
                break
            except Exception as exc:  # 429s: wait and retry the whole tournament
                if attempt == tries - 1:
                    raise
                print(f"{slug}: {type(exc).__name__}: {str(exc)[:120]}; retrying in {pause:.0f} s")
                time.sleep(pause)
        bad = [q for q in questions if q.state is None or q.state.value not in ("closed", "resolved")]
        if bad:
            raise SystemExit(f"{slug}: {len(bad)} questions are neither closed nor resolved; stopping")
        posts = Counter(q.id_of_post for q in questions)
        counts[slug] = {
            "questions": len(questions),
            "by_type": dict(Counter(type(q).__name__ for q in questions)),
            "by_state": dict(Counter(q.state.value for q in questions)),
            "group_posts": sum(1 for n in posts.values() if n > 1),
            "log_scaled": sum(1 for q in questions if getattr(q, "zero_point", None) is not None),
        }
        for q in questions:
            rows.append({"tournament": slug, "kind": type(q).__name__, "data": q.model_dump(mode="json", exclude={"api_json"})})
        time.sleep(5)
    path = DATA / f"closed-{date.today().isoformat()}.json"
    DATA.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"counts": counts, "questions": rows}))
    print(json.dumps(counts, indent=1))
    print(f"saved {len(rows)} questions to {path.relative_to(ROOT)}")
    return path


def load(path: Path) -> list:
    import forecasting_tools as ft

    classes = {
        name: getattr(ft, name)
        for name in ("BinaryQuestion", "NumericQuestion", "DiscreteQuestion", "MultipleChoiceQuestion", "DateQuestion")
    }
    out = []
    for row in json.loads(path.read_text())["questions"]:
        cls = classes.get(row["kind"])
        if cls is not None:
            out.append(cls.model_validate(row["data"]))
    return out


# ---- numeric texts ----------------------------------------------------------------


def _sig(x: float, n: int = 5) -> float:
    return float(f"{x:.{n}g}")


def _magnitude(a: float):
    for m, word, letter in MAGNITUDES:
        if abs(a) >= m:
            return m, word, letter
    return None


def formats(values: list[float], q) -> dict[str, list[tuple[str, float, float | None]]]:
    """Per format, one (written text, correct parse, slipped parse or None) per level.
    A format is left out when it doesn't fit every value."""
    import numeric_guards

    unit = q.unit_of_measure or ""
    um = numeric_guards.unit_magnitude(unit)
    lower, upper = numeric_guards._bounds(q)
    plain = numeric_guards._plain
    out: dict[str, list] = {}

    out["plain"] = [(plain(_sig(v)), _sig(v), None) for v in values]
    out["bold"] = out["plain"]
    if unit:
        out["with unit"] = [(f"{plain(_sig(v))} {unit}", _sig(v), None) for v in values]
    if all(abs(v) >= 1000 for v in values):
        rows = []
        for v in values:
            text = f"{v:,.0f}" if abs(v) >= 1e4 else f"{v:,.1f}"
            rows.append((text, float(text.replace(",", "")), None))
        out["commas"] = rows
    if all(abs(v) >= 1e4 for v in values):
        rows = []
        for v in values:
            text = f"{v:.3e}"
            rows.append((text, float(text), None))
        out["scientific"] = rows
    # Magnitude words and letters, for the value in absolute terms (unit magnitude included).
    absolute = [v * um for v in values]
    if all(_magnitude(a) for a in absolute):
        words, letters = [], []
        for a in absolute:
            m, word, letter = _magnitude(a)
            mant = float(f"{a / m:.4g}")
            correct = mant * m / um
            words.append((f"{mant:g} {word}", correct, mant))
            # sign first ("-$48.6K"); the reader doesn't take a sign after the currency symbol
            letters.append((f"{'-' if mant < 0 else ''}${abs(mant):g}{letter}", correct, mant))
        out["magnitude word"] = words
        out["magnitude letter"] = letters
    if um > 1:
        rows = []
        for a in absolute:
            text = f"{a:,.0f}"
            written = float(text.replace(",", ""))
            rows.append((text, written / um, written))
        out["full number (unit has magnitude)"] = rows
    # What "%" means follows the unit: a percentage unit means the number as written; otherwise a
    # range within +-1.5 is a fraction, and a 0-to-100 range is percent. Other ranges are ambiguous
    # (a ratio on -2..2 written as "-2%"), so no percent text is generated for them.
    pct = numeric_guards.percent_question(q)
    small = max(abs(lower), abs(upper)) <= 1.5
    if pct or (lower >= 0 and upper <= 100 and not small):
        out["percent"] = [(f"{_sig(v, 4):g}%", _sig(v, 4), _sig(v, 4) / 100) for v in values]
    elif small:
        out["percent of a fraction"] = [(f"{_sig(v * 100, 4):g}%", _sig(v * 100, 4) / 100, _sig(v * 100, 4)) for v in values]
    return out


def text_for(rows, bold: bool) -> str:
    label = "**Percentile {}:**" if bold else "Percentile {}:"
    lines = [f"{label.format(level)} {text}" for level, (text, _, _) in zip(LEVELS, rows)]
    return "Reasoning about the question.\n\nThe last value was reported recently.\n\n" + "\n".join(lines) + "\n"


def accepted(values: list[float], q) -> str | None:
    from forecasting_tools import NumericDistribution, Percentile

    try:
        NumericDistribution.from_question([Percentile(percentile=lv / 100, value=v) for lv, v in zip(LEVELS, values)], q)
        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {str(exc)[:200]}"


def replay_numeric(questions) -> tuple[dict, list]:
    import numeric_guards
    from forecasting_tools import DiscreteQuestion, NumericQuestion, Percentile

    stats: dict = defaultdict(Counter)
    leads = []
    for q in questions:
        if not isinstance(q, (NumericQuestion, DiscreteQuestion)):
            continue
        if getattr(q, "zero_point", None) is not None:
            stats[("log-scaled", "skipped")]["questions"] += 1
            continue
        try:
            numeric_guards.reparse_instructions(q)
        except Exception as exc:
            leads.append({"q": q.page_url, "kind": "reparse_instructions raised", "detail": repr(exc)})
        lower, upper = numeric_guards._bounds(q)
        for position, fractions in POSITIONS.items():
            values = [lower + f * (upper - lower) for f in fractions]
            for fmt, rows in formats(values, q).items():
                key = (fmt, position)
                s = stats[key]
                s["cases"] += 1
                text = text_for(rows, bold=fmt == "bold")
                correct = [Percentile(percentile=lv / 100, value=c) for lv, (_, c, _) in zip(LEVELS, rows)]
                problem = numeric_guards.units_mismatch(correct, text, q)
                if problem:
                    s["false flags"] += 1
                    leads.append({"q": q.page_url, "kind": "false flag", "format": fmt, "position": position,
                                  "unit": q.unit_of_measure, "bounds": [lower, upper], "text": text.splitlines()[-1],
                                  "detail": problem})
                rejected = accepted([c for _, c, _ in rows], q)
                if rejected:
                    s["library rejects correct"] += 1
                    leads.append({"q": q.page_url, "kind": "library rejects correct parse", "format": fmt,
                                  "position": position, "bounds": [lower, upper], "detail": rejected})
                # A slip equal to the correct parse isn't a slip (a unit that carries the magnitude).
                if all(slip is not None and not math.isclose(slip, c, rel_tol=1e-9) for _, c, slip in rows):
                    s["slips"] += 1
                    slipped = [Percentile(percentile=lv / 100, value=sl) for lv, (_, _, sl) in zip(LEVELS, rows)]
                    if numeric_guards.units_mismatch(slipped, text, q):
                        s["slips flagged"] += 1
                    elif accepted([sl for _, _, sl in rows], q):
                        s["slips missed, library rejects"] += 1
                    else:
                        s["slips missed and accepted"] += 1
                        leads.append({"q": q.page_url, "kind": "slip missed and accepted", "format": fmt,
                                      "position": position, "unit": q.unit_of_measure, "bounds": [lower, upper],
                                      "text": text.splitlines()[-1]})
    return stats, leads


# ---- multiple choice --------------------------------------------------------------


def _probs(n: int) -> list[float]:
    raw = list(range(1, n + 1))
    total = sum(raw)
    return [r / total for r in raw]


def mc_variants(options: list[str]):
    """(name, parsed (names, probabilities), what it should do: unchanged / rescaled / raise)."""
    import numeric_guards

    keys = [numeric_guards.option_key(o) for o in options]
    unique = len(set(keys)) == len(keys)
    may_strip = not any(k.startswith("option") for k in keys)
    probs = _probs(len(options))

    def names(transform):
        return [transform(o) for o in options]

    def by_key(transformed):  # matched exactly, or by key when keys are unique
        return "unchanged" if transformed == options or unique else "raise"

    out = [("exact", (options, probs), "unchanged")]
    for label, transform in [
        ("lower case", str.lower),
        ("upper case", str.upper),
        ("extra spaces", lambda o: "  " + o.replace(" ", "  ") + " "),
        ("dashes and quotes", lambda o: o.replace("-", "–").replace("'", "’")),
    ]:
        t = names(transform)
        out.append((label, (t, probs), by_key(t)))
    prefixed = [f"Option {chr(65 + i)}: {o}" for i, o in enumerate(options)]
    out.append(("Option X: prefix", (prefixed, probs), "unchanged" if unique and may_strip else "raise"))
    out.append(("numbered (not handled)", ([f"{i + 1}. {o}" for i, o in enumerate(options)], probs), None))
    out.append(("missing option", (options[:-1], probs[:-1]), "raise"))
    out.append(("duplicate option", (options + options[:1], probs + probs[:1]), "raise"))
    for total, expect in [(0.995, "unchanged"), (0.93, "rescaled"), (0.98, "rescaled"), (1.04, "rescaled"), (1.12, "raise")]:
        out.append((f"sum {total}", (options, [p * total for p in probs]), expect))
    zero = [0.0] + [p / (1 - probs[0]) for p in probs[1:]]
    out.append(("one option at 0", (options, zero), "unchanged"))
    return out


def replay_mc(questions) -> tuple[dict, list]:
    import numeric_guards
    from forecasting_tools import MultipleChoiceQuestion, PredictedOption

    stats: dict = defaultdict(Counter)
    leads = []
    for q in questions:
        if not isinstance(q, MultipleChoiceQuestion):
            continue
        options = [str(o) for o in q.options]
        numeric_guards.mc_reparse_instructions(options)
        for label, (names, probs), expect in mc_variants(options):
            parsed = [PredictedOption(option_name=n, probability=p) for n, p in zip(names, probs)]
            try:
                result, rescaled_from = numeric_guards.build_option_list(parsed, options)
                outcome = "rescaled" if rescaled_from is not None else "unchanged"
                got = [p.option_name for p in result.predicted_options]
                if got != options:
                    outcome = "wrong order or names"
            except ValueError:
                outcome = "raise"
            stats[label][outcome] += 1
            if expect is not None and outcome != expect:
                stats[label]["not as expected"] += 1
                leads.append({"q": q.page_url, "kind": "G1 not as expected", "variant": label, "expected": expect,
                              "got": outcome, "options": options})
    return stats, leads


# ---- main -------------------------------------------------------------------------


def replay(path: Path) -> None:
    questions = load(path)
    num_stats, num_leads = replay_numeric(questions)
    mc_stats, mc_leads = replay_mc(questions)
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    code = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ("numeric_guards.py", "backtest/replay_shapes.py")}
    report = {
        "data": path.name,
        "data_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "git_head": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "code_sha256": code,
        "counts": json.loads(path.read_text())["counts"],
        "numeric": {f"{fmt} | {pos}": dict(c) for (fmt, pos), c in sorted(num_stats.items())},
        "multiple_choice": {label: dict(c) for label, c in mc_stats.items()},
        "leads": num_leads + mc_leads,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "r0-replay.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"{len(questions)} questions loaded from {path.name}")
    print("\nNumeric and discrete (format | position: counts)")
    for k, v in report["numeric"].items():
        print(f"  {k}: {v}")
    print("\nMultiple choice (variant: outcomes)")
    for k, v in report["multiple_choice"].items():
        print(f"  {k}: {v}")
    kinds = Counter(lead["kind"] for lead in report["leads"])
    print(f"\nLeads: {dict(kinds)}  (details in {out.relative_to(ROOT)})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["fetch", "replay"])
    parser.add_argument("--data", type=Path, help="replay: the closed-<date>.json file (default: newest)")
    args = parser.parse_args()
    if args.command == "fetch":
        fetch()
        return
    path = args.data or max(DATA.glob("closed-*.json"), default=None)
    if path is None:
        raise SystemExit("No backtest/data/closed-*.json; run fetch first.")
    replay(path)


if __name__ == "__main__":
    main()
