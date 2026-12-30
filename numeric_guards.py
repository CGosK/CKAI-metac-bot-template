"""
Guards for multiple-choice and numeric forecasts (no model calls here).

G1, multiple choice: match parsed option names to the question's options on a
normalised key, require each option once, and rescale probability sums between
0.90 and 1.10 (0.99 to 1.01 is left to the library) instead of letting the
library reject the whole prediction. When the forecaster ends with the
template's own "Option_A: p" ... "Option_N: p" lines, they are read in question
order without the LLM parser (a dry run on closed questions: 104 of 120
multiple-choice forecasts ended that way, and the parser lost 9 of them by
refusing to map the letters or disagreeing between its two samples).

G2, numeric units: compare the parser's percentiles with the forecaster's own
"Percentile NN: value" lines (the "2.4 million parsed as 2.4" slip, or a
percentage parsed as a fraction). Each written value is turned into the
question's unit in every way it could be meant: magnitude words applied and
divided by a magnitude the unit carries ("300 thousand" on a "thousand people"
question is 300), a bare number read both as written and in the unit's
magnitude ("$300,000" on a "million $" question may be 0.3), and a single
letter also read as the unit itself when the question's unit names it ("5 m"
on a metres question). A level is flagged only if every reading differs from
the parser's by 100x or more and the reading sits inside the range (25% slack),
and then:
- on linear questions, the parser's value sits in the outer 1% of the range, or
  it carries the slip's own signature: the written number with its magnitude
  word dropped, or a written percentage divided by 100 when the question is in
  percent (on a range that spans zero, a slip lands mid-range);
- on log-scaled questions, it carries the signature (magnitude word or percent),
  so an equivalent unit the reader doesn't know ("12.5 GW" on an MW question)
  never flags.
What "%" means follows the question: a percent unit (or, with no unit, percent
in the question text) means "5%" is 5; otherwise a range within -1.5 to 1.5
reads "5%" as 0.05 too. The forecast is flagged when at least 3 levels are found
in both and at least half of them are flagged. Round 7's 672 saved forecasts
and replays of every real closed-question shape (backtest/replay_shapes.py):
no correct parse flagged.

Used by CkaiBot (ckai_bot.py); see benchmarks/PLAN-numeric-guards.md (local).
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from collections.abc import Sequence
from decimal import Decimal
from typing import NamedTuple

from forecasting_tools import Percentile, PredictedOption, PredictedOptionList

logger = logging.getLogger(__name__)

# ---- G1: multiple choice ---------------------------------------------------------

SUM_UNCHANGED = (0.99, 1.01)  # the library normalises these itself
SUM_RESCALED = (0.90, 1.10)

_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")
_QUOTES = {ord("‘"): "'", ord("’"): "'", ord("“"): '"', ord("”"): '"'}
_OPTION_PREFIX = re.compile(r"^option\s*(?:[a-z0-9]{1,2}\s*[:.)\-]|[:.)\-])?\s*", re.IGNORECASE)


def option_key(name: str) -> str:
    """Casefold, unify dashes and quotes, collapse spaces."""
    text = unicodedata.normalize("NFKC", str(name)).translate(_DASHES).translate(_QUOTES)
    return " ".join(text.split()).strip().casefold()


def _strip_option_prefix(name: str) -> str:
    return _OPTION_PREFIX.sub("", str(name).strip(), count=1)


def match_options(parsed: Sequence[PredictedOption], options: Sequence[str]) -> list[PredictedOption]:
    """Parsed options in the question's order with its canonical names. Raises
    ValueError if any option is missing, extra, duplicated or ambiguous."""
    options = [str(o) for o in options]
    keys = [option_key(o) for o in options]
    unique_keys = len(set(keys)) == len(keys)
    by_key = {k: o for k, o in zip(keys, options)} if unique_keys else {}
    # Only strip an "Option ..." prefix when no real option name starts with "option".
    may_strip = not any(k.startswith("option") for k in keys)
    found: dict[str, float] = {}
    for item in parsed:
        name = str(item.option_name)
        canonical = None
        if name in options:
            canonical = name
        elif by_key:
            canonical = by_key.get(option_key(name))
            if canonical is None and may_strip:
                stripped = _strip_option_prefix(name)
                if stripped != name:
                    canonical = by_key.get(option_key(stripped))
        if canonical is None:
            raise ValueError(f"Parsed option {name!r} matches none of {options}")
        if canonical in found:
            raise ValueError(f"Option {canonical!r} parsed more than once")
        found[canonical] = float(item.probability)
    missing = [o for o in options if o not in found]
    if missing:
        raise ValueError(f"Parsed options miss {missing}")
    return [PredictedOption(option_name=o, probability=found[o]) for o in options]


# "Option_A: 0.36", "**Option B:** 36%", "- Option_C (Anthropic): 0.2": the template asks the
# forecaster for its final probabilities in question order as Option_A to Option_N.
_LABEL_LINE = re.compile(
    r"^\s*(?:[-*\u2022]\s*)?\**\s*Option[_ ]?([A-Z])\b\s*(?:\(([^)\n]*)\))?\s*\**\s*[:=]\s*\**\s*"
    r"(\d+(?:\.\d+)?|\.\d+)\s*(%)?\s*\**\s*$",
    re.IGNORECASE,
)
# The template's parser refuses a text that concludes the question has already resolved;
# the label reader steps aside for such texts and leaves that call to the parser. Best
# effort: a pattern can't match the parser's judgement, and over-declining only means
# the parser reads the text.
_RESOLVED_TEXT = re.compile(
    r"\balready\b[^.\n]{0,40}?\b(?:resolved|decided|settled|known|determined)\b"
    r"|\b(?:has|have|had)\s+(?:already\s+)?(?:been\s+)?resolved\b",
    re.IGNORECASE,
)


def read_option_labels(text: str, options: Sequence[str]) -> list[PredictedOption] | None:
    """The forecaster's final "Option_A: p" ... "Option_N: p" lines, read in question
    order, which is the order the template's prompt gives them in. Only when the text
    ends with exactly one such line per option, A to N in order, and the line before
    them isn't another; otherwise None and the LLM parser reads the text. It also
    declines when:
    - a name written after a label isn't that position's option ("Option_A (Green)"
      when Green is the third option), or an option is itself named like a label (a
      single letter, or starting with "option");
    - the text says the question has already resolved (the parser's call);
    - the scale is mixed (some lines with %, some without), or values without % don't
      sum to 1 (0.99 to 1.01; above 1 they're read as percent and must sum to 100).
    Only an all-% block goes on to G1's rescaling of sums between 0.90 and 1.10."""
    n = len(options)
    if not 2 <= n <= 26:
        return None
    keys = [option_key(o) for o in options]
    if any((len(k) == 1 and k.isalpha()) or k.startswith("option") for k in keys) or _RESOLVED_TEXT.search(str(text)):
        return None
    lines = [line for line in str(text).strip().splitlines() if line.strip()]
    if len(lines) < n or (len(lines) > n and _LABEL_LINE.match(lines[-n - 1])):
        return None
    matches = [_LABEL_LINE.match(line) for line in lines[-n:]]
    if not all(matches) or [m.group(1).upper() for m in matches] != [chr(65 + i) for i in range(n)]:
        return None
    if any(m.group(2) is not None and option_key(m.group(2)) != key for m, key in zip(matches, keys)):
        return None
    values = [float(m.group(3)) for m in matches]
    percents = [bool(m.group(4)) for m in matches]
    if any(percents) and not all(percents):
        return None
    if all(percents) or max(values) > 1:
        values = [v / 100 for v in values]
    if not all(percents) and not SUM_UNCHANGED[0] <= sum(values) <= SUM_UNCHANGED[1]:
        return None
    return [PredictedOption(option_name=str(o), probability=v) for o, v in zip(options, values)]


def build_option_list(
    parsed: Sequence[PredictedOption], options: Sequence[str]
) -> tuple[PredictedOptionList, float | None]:
    """A PredictedOptionList from parsed options. Returns (list, rescaled_from):
    rescaled_from is the original sum when it was rescaled, else None."""
    matched = match_options(parsed, options)
    probs = [p.probability for p in matched]
    if any(not math.isfinite(p) or p < 0 or p > 1 for p in probs):
        raise ValueError(f"Option probabilities out of range: {probs}")
    total = sum(probs)
    rescaled_from = None
    if not SUM_UNCHANGED[0] <= total <= SUM_UNCHANGED[1]:
        if not SUM_RESCALED[0] <= total <= SUM_RESCALED[1]:
            raise ValueError(f"Option probabilities sum to {total:.3f}, too far from 1 to rescale")
        matched = [
            PredictedOption(option_name=p.option_name, probability=p.probability / total) for p in matched
        ]
        rescaled_from = total
    return PredictedOptionList(predicted_options=matched), rescaled_from


# ---- G2: numeric units -----------------------------------------------------------

RATIO = 100.0  # the two readings must differ by at least this factor
EDGE = 0.01  # "at the edge": within 1% of the range from a bound (log space on log-scaled questions)
SLACK = 0.25  # the forecaster's reading may sit up to 25% of the range outside it

_WORD_MAGNITUDE = {
    "thousand": 1e3, "k": 1e3,
    "million": 1e6, "mn": 1e6, "m": 1e6, "mm": 1e6,
    "billion": 1e9, "bn": 1e9, "b": 1e9,
    "trillion": 1e12, "tn": 1e12, "t": 1e12,
}
_LETTER_MAGNITUDE = {"k": 1e3, "m": 1e6, "b": 1e9, "t": 1e12}
_PERCENTILE_LINE = re.compile(
    r"percentile\s*(\d{1,2})\s*[*_]*\s*[:=]\s*[*_]*\s*[~≈]?\s*(?P<sign>[-−])?\s*[$€£]?\s*"
    r"(?P<num>(?>\d[\d,]*(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?)(?!\d|\.\d)"
    r"(?:[ \t]*(?P<mag>thousand|million|billion|trillion|mn|mm|bn|tn|k|m|b|t)(?![a-z\u00b2\u00b3/]))?"
    r"[ \t]*(?P<pct>%)?"
    r"(?P<range>[ \t]*(?:to|-|–|—)[ \t]*[$€£]?\d)?",
    re.IGNORECASE,
)
# Magnitudes carried by a question's unit: words ("thousand people", "Millions of USD", "bn") or a
# single letter next to a currency ("$M", "B $", "M USD"). A bare "m" or "K" (metres, kelvin) isn't one.
_UNIT_WORD = re.compile(r"\b(thousands?|millions?|billions?|trillions?|mn|mm|bn|tn)\b", re.IGNORECASE)
_UNIT_LETTER = re.compile(
    r"(?:[$€£]|\b(?:usd|eur|gbp)\b)\s*([kmbt])\b|\b([kmbt])\s*(?:[$€£]|\b(?:usd|eur|gbp)\b)",
    re.IGNORECASE,
)


class Reading(NamedTuple):
    """One "Percentile NN:" value as written: the signed number, its magnitude word as written (if any)
    and whether it carried %."""

    number: float
    word: str | None
    percent: bool


def read_declared_percentiles(text: str) -> dict[int, Reading]:
    """The last value written for each "Percentile NN:" level. Values written as a range
    ("1,000 to 2,000") are skipped. Empty if none are found."""
    found: dict[int, Reading] = {}
    for m in _PERCENTILE_LINE.finditer(text or ""):
        if m.group("range"):
            continue
        try:
            number = float(m.group("num").replace(",", ""))
        except ValueError:
            continue
        if not math.isfinite(number):
            continue
        if m.group("sign"):
            number = -number
        word = m.group("mag") or None
        found[int(m.group(1))] = Reading(number, word, bool(m.group("pct")))
    return found


def unit_magnitude(unit: str | None) -> float:
    """The magnitude a question's unit carries (1e6 for "million $"), else 1."""
    if not unit:
        return 1.0
    m = _UNIT_WORD.search(unit)
    if m:
        word = m.group(1).lower()
        return _WORD_MAGNITUDE[word[:-1] if word.endswith("s") and word[:-1] in _WORD_MAGNITUDE else word]
    m = _UNIT_LETTER.search(unit)
    if m:
        return _LETTER_MAGNITUDE[(m.group(1) or m.group(2)).lower()]
    return 1.0


# A single letter after a number is read as the unit itself (not a magnitude) only when the question's
# unit names that unit: "5 m" on a metres question, "300 K" on kelvin, "5 t" on tonnes, "8 b" on bytes.
_LITERAL_LETTER_UNITS = {
    "m": re.compile(r"^\s*m\s*$|\bmet(?:re|er)s?\b", re.IGNORECASE),
    "k": re.compile(r"^\s*k\s*$|\bkelvin\b", re.IGNORECASE),
    "t": re.compile(r"^\s*t\s*$|\btonnes?\b|\btons?\b", re.IGNORECASE),
    "b": re.compile(r"^\s*b\s*$|\bbytes?\b", re.IGNORECASE),
}


# Percent, per cent, percentage (points), pp, p.p., ppt, pct, %. Not percentile,
# per centimetre or "pp." (pages).
_PERCENT_WORD = re.compile(r"%|\bper[- ]?cent(?:age)?s?\b", re.IGNORECASE)
_PERCENT_ABBREV = re.compile(
    r"\bpp\b(?!\.)|\bp\.\s?p\.|\b(?:ppts?|pcts?)\b\.?(?=\s*(?:$|points?\b|pts?\b|change\b|of\b|\())",
    re.IGNORECASE,
)
# With no unit, only phrasing that states the answer's unit counts, not a passing
# "100 percent renewable" in the question.
_PERCENT_TEXT = re.compile(
    r"\b(?:in|as an?|what)\s+per[- ]?cent(?:age)?s?\b|\bpercentage\b(?!\s+(?:decline|drop|fall|increase|rise|gain|growth|change)\b)|\bper[- ]?cent(?:age)?\s+change\b"
    r"|\(\s*(?:%|per[- ]?cent)\s*\)|\bin\s+%",
    re.IGNORECASE,
)


def percent_unit(unit: str | None) -> bool:
    """The unit is a percentage or percentage points, so "5%" means 5."""
    if not unit:
        return False
    if _PERCENT_WORD.search(unit):
        return True
    # pp for pages, ppt for parts per trillion and PCT for the patent treaty aren't percentages
    lowered = unit.lower()
    if any(word in lowered for word in ("page", "trillion", "parts per", "patent", "ng/")):
        return False
    return bool(_PERCENT_ABBREV.search(unit))


def percent_question(question) -> bool:
    """The question is in percent: by its unit, or by its text when it states no unit."""
    unit = (getattr(question, "unit_of_measure", None) or "").strip()
    if unit:
        return percent_unit(unit)
    return bool(_PERCENT_TEXT.search(getattr(question, "question_text", None) or ""))


def _candidates(
    reading: Reading, unit_mag: float, small_range: bool, unit: str | None, pct: bool = False
) -> list[float]:
    """What the forecaster's written value could mean in the question's unit."""
    values = []
    if reading.word:
        word = reading.word.lower()
        values.append(reading.number * _WORD_MAGNITUDE[word] / unit_mag)
        if len(word) == 1 and unit and _LITERAL_LETTER_UNITS[word].search(unit):
            values.append(reading.number)
    else:
        values.append(reading.number)
        if unit_mag != 1:  # "$300,000" on a "million $" question
            values.append(reading.number / unit_mag)
    # A fraction range ("5%" means 0.05), unless the unit says the value is in percent.
    if reading.percent and small_range and not pct:
        values += [v / 100 for v in values]
    return values


def _bounds(question) -> tuple[float, float]:
    lower = getattr(question, "nominal_lower_bound", None)
    upper = getattr(question, "nominal_upper_bound", None)
    lower = question.lower_bound if lower is None else lower
    upper = question.upper_bound if upper is None else upper
    return float(lower), float(upper)


def _position(x: float, lower: float, upper: float, zero_point: float | None) -> float:
    """Where x sits in the range: 0 at the lower bound, 1 at the upper (log space if log-scaled)."""
    if zero_point is not None and lower > zero_point and upper > lower:
        if x <= zero_point:
            return -math.inf
        span = math.log(upper - zero_point) - math.log(lower - zero_point)
        return (math.log(x - zero_point) - math.log(lower - zero_point)) / span
    return (x - lower) / (upper - lower)


def _level_mismatch(
    parsed: float, read: float, lower: float, upper: float, zero_point: float | None, signature: bool = False
) -> bool:
    if parsed == 0 or read == 0 or (parsed > 0) != (read > 0):
        return False
    if abs(math.log10(abs(parsed)) - math.log10(abs(read))) < math.log10(RATIO) - 1e-9:
        return False
    if upper <= lower:
        return False
    read_position = _position(read, lower, upper, zero_point)
    parsed_position = _position(parsed, lower, upper, zero_point)
    read_plausible = -SLACK <= read_position <= 1 + SLACK
    if zero_point is not None:
        # Log-scaled: a 1000x slip still lands inside the range in log terms, so position can't tell
        # it apart. units_mismatch requires the slip's own signature there instead.
        return read_plausible
    parsed_at_edge = parsed_position < EDGE or parsed_position > 1 - EDGE
    # On a range that spans zero, a slip lands near zero, mid-range: the slip's own
    # signature flags it there (found by replaying real question shapes, R0).
    return read_plausible and (parsed_at_edge or signature)


def _slip_signature(parsed: float, reading: Reading) -> bool:
    """The parser returned the written number with its magnitude word dropped, or a written
    percentage divided by 100: the shape of a units slip. An unknown but equivalent unit
    ("12.5 GW" on an MW question) never has it."""
    def near(a: float, b: float) -> bool:
        return b != 0 and abs(a - b) <= 0.01 * abs(b)
    if reading.word and near(parsed, reading.number):
        return True
    return reading.percent and near(parsed, reading.number / 100)


def units_mismatch(parsed: Sequence[Percentile], text: str, question) -> str | None:
    """A reason string if the parser's percentiles look like a units slip against the
    forecaster's own lines, else None. Needs at least 3 levels found in both, and at
    least half of those flagged."""
    readings = read_declared_percentiles(text)
    if not readings:
        logger.debug("Guard G2: no 'Percentile NN:' lines found; units not checked.")
        return None
    lower, upper = _bounds(question)
    zero_point = getattr(question, "zero_point", None)
    unit = getattr(question, "unit_of_measure", None)
    unit_mag = unit_magnitude(unit)
    small_range = max(abs(lower), abs(upper)) <= 1.5
    pct = percent_question(question)
    checked = flagged = 0
    examples = []
    for p in parsed:
        level = int(round(p.percentile * 100))
        if level not in readings:
            continue
        reading = readings[level]
        checked += 1
        signature = _slip_signature(p.value, reading)
        if zero_point is not None and not signature:
            continue  # log-scaled: only the slip's own signature can flag a level
        # Mid-range on a linear question: a dropped magnitude word always counts; a percent read
        # as a fraction counts only when the unit is a percentage (otherwise it's ambiguous).
        mid_range = signature and (bool(reading.word) or pct)
        if all(_level_mismatch(p.value, c, lower, upper, zero_point, mid_range)
               for c in _candidates(reading, unit_mag, small_range, unit, pct)):
            flagged += 1
            written = f"{reading.number:g}{' ' + reading.word if reading.word else ''}{'%' if reading.percent else ''}"
            examples.append(f"p{level}: parsed {p.value:g}, written {written}")
    if checked >= 3 and flagged * 2 >= checked:
        return f"{flagged} of {checked} percentiles off by 100x or more ({'; '.join(examples[:3])})"
    return None


def _plain(x: float) -> str:
    """A number without scientific notation."""
    text = format(Decimal(repr(float(x))), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def reparse_instructions(question) -> str:
    """Extra parser instructions for the one re-parse after a units flag."""
    lower, upper = _bounds(question)
    if percent_question(question):
        percent_rule = "- Percentages: the unit is a percentage or percentage points, so '5%' is 5, not 0.05."
    elif max(abs(lower), abs(upper)) <= 1.5:
        percent_rule = "- Percentages: the range lies within -1.5 to 1.5, so '5%' is 0.05."
    else:
        percent_rule = "- Percentages: when the range runs 0 to 100, '5%' is 5, not 0.05."
    unit = question.unit_of_measure or "(unit not stated)"
    return (
        f"- Units check: the question's range is {_plain(lower)} to {_plain(upper)} in the unit: {unit}.\n"
        "- Write every value as a plain number in that unit. Write magnitude words out in full: "
        "'2.4 million' is 2400000 when the unit is people, but 2.4 when the unit is 'million people' "
        "or 'M'.\n"
        + percent_rule
    )


def mc_reparse_instructions(options: Sequence[str]) -> str:
    """Extra parser instructions for the one re-parse after a G1 failure."""
    return (
        f"- List every option exactly once, using exactly these names: {list(options)}.\n"
        "- Give each probability as a decimal between 0 and 1; together they should sum to 1."
    )


# ---- G3: forecasts reaching past the range -----------------------------------------
# forecasting-tools up to 0.3.7 rejected a distribution when any declared percentile lay more than 2x the
# range past a bound, or when none lay within the range +/-25% (numeric_report.py,
# _check_too_far_from_bounds), on open and closed bounds alike. 0.3.8 keeps that rule for closed bounds only,
# so past an open bound it accepts anything, a 1000x unit slip included. G3 therefore applies the old rule
# itself (outside_window), and the bot drops a draw G3 can't fit, as the old library did. Metaculus
# scores only the CDF on the range and the mass beyond each open bound, so where the far tail sits
# doesn't change the submission. G3 moves the far tail inside the library's window and keeps the rest:
# - open side: the points past the bound become one point at the bound carrying the library's own
#   CDF value there, F(bound), and one at 1x the range past it carrying the outermost declared
#   percentile. Inside the range the CDF is unchanged (F(bound) lies on the segment the library
#   would have drawn), and so is the mass beyond the bound.
# - closed side: the points past the bound are clipped to it, which is what the library does later
#   (_add_explicit_upper_lower_bound_percentiles) for any value past a closed bound.
# - every point past one open bound and none within the range +/-25% (27552): the library has only a
#   line from the other bound, which the forecaster never declared, so the in-range mass is set near
#   zero (_MIN_INRANGE) and the library's standardisation adds its own minimum (about 1%); the CDF at
#   the other bound is kept. Otherwise (points in range, near it, or on both sides) G3 keeps exactly
#   the library's CDF at both bounds, what it would submit had the far tail been inside its window.
# A final check refuses the fit if the CDF at either bound moved by more than BOUND_TOLERANCE from
# that target. It does nothing when the old rule accepts the distribution, and refuses (returns it
# unchanged, with a note: the bot then drops the draw) when a numeric value is more than FAR_REFUSE ranges past a bound (on log-scaled questions,
# more than LOG_FACTOR_REFUSE times the bound, measured from the zero point): that looks like a units or parse slip, and a fitted slip would
# be a confident wrong forecast. The caller also checks that the parsed values match the forecaster's
# written lines before using a fit (parsed_matches_written).

FAR_REFUSE = 10.0  # ranges past a bound beyond which a linear numeric forecast is refused, not fitted
LOG_FACTOR_REFUSE = 100.0  # on log-scaled questions: a value more than 100x past a bound (from the zero point)
_MIN_INRANGE = 1e-3  # declared in-range mass when no declared point is in range
_STEP = 1e-4  # smallest gap kept between declared percentiles (the library needs 5e-5)
_LOW_REPEAT_GAP = 1e-6  # of the range (log-scaled: of the distance to the zero point): spacing of repeated values
BOUND_TOLERANCE = 0.01  # the most the CDF at a bound may move from its target
# The library's own out-of-range errors (0.3.7 and earlier: "the bounds"; 0.3.8: "the closed bounds").
_TOO_FAR_ERRORS = ("far exceeding the bounds", "far exceeding the closed bounds", "No declared percentiles are within")


class Fit(NamedTuple):
    percentiles: list[Percentile]
    fitted: bool
    note: str | None  # None when the input needs no fit; a note without a fit means: don't submit this draw


def _float_bounds(question) -> tuple[float, float]:
    lo, hi = question.lower_bound, question.upper_bound
    if hasattr(lo, "timestamp"):
        return lo.timestamp(), hi.timestamp()
    return float(lo), float(hi)


def outside_window(values: Sequence[float], lo: float, hi: float) -> bool:
    """forecasting-tools' out-of-range rule up to 0.3.7, on open and closed bounds alike: no value within
    the range +/-25%, or any value more than 2x the range past a bound."""
    span = hi - lo
    near = any(lo - 0.25 * span <= v <= hi + 0.25 * span for v in values)
    far = any(v < lo - 2 * span or v > hi + 2 * span for v in values)
    return far or not near


def _library_error(percentiles: Sequence[Percentile], question) -> str | None:
    from forecasting_tools import NumericDistribution

    try:
        NumericDistribution.from_question(list(percentiles), question)
    except ValueError as error:  # pydantic's ValidationError is a ValueError
        return str(error)
    return None


def _loose(percentiles: Sequence[Percentile], question):
    """The library's distribution without the validation that rejected it, repeated values handled
    as the library does, so its CDF can be read at the bounds."""
    from forecasting_tools import NumericDistribution
    from forecasting_tools.data_models.questions import DateQuestion

    lo, hi = _float_bounds(question)
    dist = NumericDistribution(
        declared_percentiles=list(percentiles),
        open_upper_bound=question.open_upper_bound,
        open_lower_bound=question.open_lower_bound,
        upper_bound=hi,
        lower_bound=lo,
        zero_point=question.zero_point,
        cdf_size=question.cdf_size,
        strict_validation=False,
        standardize_cdf=False,
        is_date=isinstance(question, DateQuestion),
    )
    dist.declared_percentiles = dist._check_and_update_repeating_values(list(percentiles))
    return dist


def cdf_at_bound(percentiles: Sequence[Percentile], question, side: str) -> float:
    """The library's (unstandardised) CDF at the lower ("lower") or upper ("upper") bound."""
    return float(_loose(percentiles, question)._get_cdf_at(0.0 if side == "lower" else 1.0))


def _cdf(loose, location: float) -> float | None:
    try:
        return float(loose._get_cdf_at(location))
    except (ValueError, ZeroDivisionError):
        return None


def fit_to_bounds(percentiles: Sequence[Percentile], question) -> Fit:
    from forecasting_tools.data_models.questions import DateQuestion

    points = sorted(percentiles, key=lambda p: p.percentile)
    error = _library_error(points, question)
    if error is not None and not any(e in error for e in _TOO_FAR_ERRORS):
        return Fit(list(percentiles), False, None)  # another problem: the library rejects it for that
    lo, hi = _float_bounds(question)
    if not outside_window([p.value for p in points], lo, hi):
        return Fit(list(percentiles), False, None)
    span = hi - lo
    if span <= 0:
        return Fit(list(percentiles), False, "not fitted: the range is empty")
    loose = _loose(points, question)
    if not isinstance(question, DateQuestion):  # dates can't slip units; the caller checks them as written
        zp = question.zero_point
        if zp is None:
            worst = max(max(lo - p.value, p.value - hi) for p in points) / span
            what = "the range"
        else:  # log-scaled: a slip is a factor, so measure it as one (a 1000x slip stays a 1000x slip)
            worst = max(max((p.value - zp) / (hi - zp), (lo - zp) / max(p.value - zp, 1e-300)) for p in points)
            what = "the bound (as a factor)"
        if worst > (FAR_REFUSE if zp is None else LOG_FACTOR_REFUSE):
            return Fit(list(percentiles), False,
                       f"refused: a value is {worst:.0f}x {what} past a bound (units or parse slip?)")
    below = [p for p in points if p.value < lo]
    inside = [p for p in points if lo <= p.value <= hi]
    above = [p for p in points if p.value > hi]
    window = [p for p in points if lo - 0.25 * span <= p.value <= hi + 0.25 * span]

    # Targets: the CDF the fit must have at each bound.
    f_lo, f_hi = _cdf(loose, 0.0), _cdf(loose, 1.0)
    minimum = (not window and not inside and not (below and above)
               and (question.open_upper_bound if above else question.open_lower_bound))
    if minimum and above:  # every point far past the open upper bound
        f_lo = f_lo if (f_lo is not None and question.open_lower_bound) else 0.0
        f_hi = f_lo + _MIN_INRANGE
    elif minimum and below:  # every point far past the open lower bound
        f_hi = f_hi if (f_hi is not None and question.open_upper_bound) else 1.0
        f_lo = f_hi - _MIN_INRANGE
    if (below and question.open_lower_bound and f_lo is None) or (above and question.open_upper_bound and f_hi is None):
        return Fit(list(percentiles), False, "not fitted: no library CDF value at a bound")
    notes: list[str] = ["in-range mass set to the minimum"] if minimum else []

    lower: list[Percentile] = []
    if below and not question.open_lower_bound:
        lower = [Percentile(value=lo, percentile=p.percentile) for p in below]
        notes.append(f"{len(below)} below the closed lower bound clipped to it")
    elif below:
        nxt = min((p.percentile for p in inside + above), default=1.0)
        f = min(f_lo, nxt - _STEP)
        bottom = below[0].percentile
        far = lo - span
        if question.zero_point is not None:  # stay above the zero point on log-scaled questions
            far = lo - min(span, (lo - question.zero_point) / 2)
        if f > bottom + _STEP:
            lower = [Percentile(value=far, percentile=bottom), Percentile(value=lo, percentile=f)]
        else:
            lower = [Percentile(value=lo, percentile=max(bottom, f))]
        notes.append(f"{len(below)} below the open lower bound moved; F(lower)={lower[-1].percentile:.4f}")
    elif minimum and question.open_lower_bound and f_lo > _STEP:  # keep the mass below, as the library had it
        lower = [Percentile(value=lo, percentile=f_lo)]

    upper: list[Percentile] = []
    if above and not question.open_upper_bound:
        upper = [Percentile(value=hi, percentile=p.percentile) for p in above]
        notes.append(f"{len(above)} above the closed upper bound clipped to it")
    elif above:
        prev = max((p.percentile for p in lower + inside), default=0.0)
        f = max(f_hi, prev + _STEP)
        top = above[-1].percentile
        if f < top - _STEP:
            upper = [Percentile(value=hi, percentile=f), Percentile(value=hi + span, percentile=top)]
        elif top > prev + _STEP:
            upper = [Percentile(value=hi, percentile=top)]
        notes.append(f"{len(above)} above the open upper bound moved; "
                     f"F(upper)={upper[0].percentile if upper else prev:.4f}")
    elif minimum and question.open_upper_bound and f_hi < 1 - _STEP:  # keep the mass above
        upper = [Percentile(value=hi, percentile=f_hi)]

    fitted = lower + inside + upper
    still = _library_error(fitted, question) if len(fitted) >= 2 else "fewer than 2 points left"
    if still is None and outside_window([p.value for p in fitted], lo, hi):
        still = "values still too far past the range"
    if still is not None:
        return Fit(list(percentiles), False, f"not fitted: the fit still fails ({still.splitlines()[-1][:200]})")
    fitted_loose = _loose(fitted, question)
    for location, target in ((0.0, f_lo), (1.0, f_hi)):
        got = _cdf(fitted_loose, location)
        if target is not None and (got is None or abs(got - target) > BOUND_TOLERANCE):
            return Fit(list(percentiles), False,
                       f"not fitted: the CDF at a bound would move from {target:.4f} to {got}")
    return Fit(fitted, True, "; ".join(notes))


def separate_low_repeats(percentiles: Sequence[Percentile], question) -> list[Percentile]:
    """Repeated values at or below an open lower bound (say p10 and p20 both 0 on a 0 to 100 range), spread
    slightly apart. Repeats below the bound spread downwards. Repeats at the bound spread upwards, because the
    library counts an outcome equal to the bound as inside the range. A step is at most a millionth of the range
    and never reaches a neighbouring value; on log-scaled questions, repeats at or below the zero point, which
    have no position there, move to just under the bound (or the next value), as the library itself does."""
    points = sorted(percentiles, key=lambda p: p.percentile)
    if not question.open_lower_bound:
        return points
    lo, hi = _float_bounds(question)
    zero = question.zero_point
    values = [p.value for p in points]
    out: list[Percentile] = []
    for i, p in enumerate(points):
        v, n = p.value, values.count(p.value)
        if n == 1 or v > lo:
            out.append(p)
            continue
        higher = min((x for x in values if x > v), default=hi)
        lower = max((x for x in values if x < v), default=None)
        if zero is not None and v <= zero < lo:
            lower, near = zero, min(higher, lo)
            v = near - 1e-3 * (near - zero)  # well clear of `higher`, whose own repeats may spread down
        gap = _LOW_REPEAT_GAP * (hi - lo)
        if zero is not None and zero < lo:
            gap = min(gap, _LOW_REPEAT_GAP * (v - zero))
        rank = values[:i].count(p.value)  # 0 for the lowest percentile of the group
        if v == lo:
            out.append(Percentile(value=v + rank * min(gap, (higher - v) / (n + 1)), percentile=p.percentile))
        else:
            step = gap if lower is None else min(gap, (v - lower) / (n + 1))
            out.append(Percentile(value=v - (n - 1 - rank) * step, percentile=p.percentile))
    return out


def build_distribution(percentiles: Sequence[Percentile], question):
    """One draw's distribution, with a CDF that can be built. NumericDistribution.from_question accepts some
    draws whose get_cdf() then raises, which used to happen at pooling and lose the whole question. The case seen:
    the lowest percentiles repeat at or below an open lower bound, and forecasting-tools (to 0.3.9) moves them to
    within 1e-10 of it, inside its own lookup tolerance. Only then are the repeats spread; if the CDF still can't
    be built this raises, and only this draw is dropped. A draw the library can use is returned untouched."""
    from forecasting_tools.data_models.numeric_report import NumericDistribution

    distribution = NumericDistribution.from_question(list(percentiles), question)
    try:
        distribution.get_cdf()
        return distribution
    except (ValueError, ArithmeticError):  # dates are large timestamps: 1e-10 is lost and the library divides by 0
        spread = separate_low_repeats(percentiles, question)
        if [p.value for p in spread] == [p.value for p in percentiles]:
            raise
    distribution = NumericDistribution.from_question(spread, question)
    distribution.get_cdf()
    return distribution


def parsed_matches_written(parsed: Sequence[Percentile], text: str, question) -> bool:
    """Every parsed percentile matches the forecaster's own "Percentile NN:" line (as written, in
    any reading G2 allows; dates to the day), with at least 3 levels found. G3 fits only then."""
    from forecasting_tools.data_models.questions import DateQuestion

    if isinstance(question, DateQuestion):
        written = read_declared_dates(text)
        if len(written) < 3 or set(written) != {int(round(p.percentile * 100)) for p in parsed}:
            return False
        for p in parsed:
            day = written.get(int(round(p.percentile * 100)))
            if day is None:
                return False
            from datetime import datetime, timezone

            if abs(datetime.fromtimestamp(p.value, timezone.utc).date() - day).days > 1:
                return False
        return True
    readings = read_declared_percentiles(text)
    if len(readings) < 3 or set(readings) != {int(round(p.percentile * 100)) for p in parsed}:
        return False  # a parse that dropped levels could drop the in-range ones
    lower, upper = _bounds(question)
    unit = getattr(question, "unit_of_measure", None)
    unit_mag = unit_magnitude(unit)
    small_range = max(abs(lower), abs(upper)) <= 1.5
    pct = percent_question(question)
    for p in parsed:
        reading = readings.get(int(round(p.percentile * 100)))
        if reading is None:
            return False
        if not any(abs(c - p.value) <= 0.01 * max(abs(c), abs(p.value)) + 1e-12
                   for c in _candidates(reading, unit_mag, small_range, unit, pct)):
            return False
    return True


# ---- G4: date forecasts before today -----------------------------------------------

_DATE_LINE = re.compile(
    r"percentile\s*(\d{1,2})\s*[*_]*\s*[:=]\s*[*_]*\s*(\d{4})-(\d{1,2})-(\d{1,2})", re.IGNORECASE
)


def read_declared_dates(text: str):
    """The last date written for each "Percentile NN: YYYY-MM-DD" level."""
    from datetime import date

    found = {}
    for m in _DATE_LINE.finditer(text or ""):
        try:
            found[int(m.group(1))] = date(int(m.group(2)), int(m.group(3)), int(m.group(4)))
        except ValueError:
            continue
    return found


def dates_before_today(parsed: Sequence[Percentile], today) -> str | None:
    """A reason string when a parsed date percentile falls more than a day before today (a date). Usually
    a slip (the event hasn't happened), but some questions can resolve to a past date, so the bot asks
    again once and keeps the second answer either way."""
    from datetime import datetime, timezone

    early = [p for p in parsed if (today - datetime.fromtimestamp(p.value, timezone.utc).date()).days > 1]
    if not early:
        return None
    first = min(early, key=lambda p: p.value)
    day = datetime.fromtimestamp(first.value, timezone.utc).date()
    return f"{len(early)} percentile(s) before today {today}, earliest p{round(first.percentile * 100)} {day}"


def date_reminder(today) -> str:
    """The one line added to the prompt for G4's single re-ask."""
    return (
        f"\n\nReminder: today is {today:%Y-%m-%d}. Some of your percentile dates are before today. If the "
        "event has not happened yet, every percentile date should be on or after today; if part of the "
        "answer can lie in the past, keep those dates and say why."
    )
