"""
Round 9 prompt arms (benchmarks/PLAN-technique-screen.md, local). Each arm is one
edit of the template's prompt (main.py) for one question type, applied by CkaiBot
when PROMPT_ARM names it; "template" changes nothing. Every edit finds the exact
template text it changes and raises if that text is missing, so a template update
can't silently turn an arm into the template.

Arms:
- template: no change (the control; for binary questions, also Metaculus's MainBot
  prompt, which equals the template).
- num11: numeric; 11 percentiles (1, 5, 10, 20, 30, 50, 70, 80, 90, 95, 99) instead of 6.
- num-oob: numeric; first state the probability below and above the range, then
  percentiles consistent with it.
- num-neutral: numeric; the open-bound sentences ("The question creator thinks the
  number is likely not higher than ...") replaced by neutral ones.
- num-logscore: numeric; a paragraph on how the forecast is scored.
- mc-noquo: multiple choice; the "extra weight on the status quo outcome" clause removed.
- mc-logscore: multiple choice; a paragraph on how the forecast is scored.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

NUMERIC_ANSWER_6 = (
    "Percentile 10: XX (lowest number value)\n"
    "Percentile 20: XX\n"
    "Percentile 40: XX\n"
    "Percentile 60: XX\n"
    "Percentile 80: XX\n"
    "Percentile 90: XX (highest number value)"
)
NUMERIC_ANSWER_11 = "\n".join(
    f"Percentile {p}: XX" + (" (lowest number value)" if p == 1 else " (highest number value)" if p == 99 else "")
    for p in (1, 5, 10, 20, 30, 50, 70, 80, 90, 95, 99)
)
NUMERIC_LAST = "The last thing you write is your final answer as:"
MC_LAST = "The last thing you write is your final probabilities for the N options"
MC_STATUS_QUO = (
    "You write your rationale remembering that (1) good forecasters put extra weight on the status quo outcome since "
    "the world changes slowly most of the time, and (2) good forecasters leave some moderate probability on most "
    "options to account for unexpected outcomes."
)
MC_NO_STATUS_QUO = (
    "You write your rationale remembering that good forecasters leave some moderate probability on most options to "
    "account for unexpected outcomes."
)
OPEN_UPPER = re.compile(r"The question creator thinks the number is likely not higher than (.+?)\.[ \t]*$", re.M)
OPEN_LOWER = re.compile(r"The question creator thinks the number is likely not lower than (.+?)\.[ \t]*$", re.M)

NUMERIC_SCORING = (
    "How your forecast is scored: by the log of the probability your distribution gives the actual outcome, compared "
    "with other forecasters. Giving the outcome very little probability costs far more than a somewhat wider "
    "distribution loses. Probability you put below the low end or above the high end of the question's range is "
    "scored like a yes/no forecast on the outcome falling there."
)
MC_SCORING = (
    "How your forecast is scored: by the log of the probability you give the option that happens, compared with other "
    "forecasters. A near-zero probability on the option that happens is very costly; extra confidence on the right "
    "option gains comparatively little."
)

ARMS = {
    "template": None,
    "num11": "numeric",
    "num-oob": "numeric",
    "num-neutral": "numeric",
    "num-logscore": "numeric",
    "mc-noquo": "multiple_choice",
    "mc-logscore": "multiple_choice",
}


class ArmError(ValueError):
    """An arm can't be applied: unknown, wrong question type, or the template text it edits is missing."""


def sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _replace_once(prompt: str, old: str, new: str, arm: str) -> str:
    if prompt.count(old) != 1:
        raise ArmError(f"arm {arm}: expected the template text once, found it {prompt.count(old)} times: {old[:60]!r}")
    return prompt.replace(old, new)


def _insert_before(prompt: str, anchor: str, text: str, arm: str) -> str:
    return _replace_once(prompt, anchor, text + "\n\n" + anchor, arm)


def _template_bounds(question) -> tuple[str, str]:
    """The bounds as main.py's bound sentences write them (nominal bounds when set, as stored)."""
    upper = question.nominal_upper_bound if getattr(question, "nominal_upper_bound", None) is not None else question.upper_bound
    lower = question.nominal_lower_bound if getattr(question, "nominal_lower_bound", None) is not None else question.lower_bound
    return f"{lower}", f"{upper}"


def apply(arm: str, kind: str, prompt: str, question=None) -> str:
    """The prompt with the arm's edit. kind: binary, numeric or multiple_choice."""
    if arm not in ARMS:
        raise ArmError(f"PROMPT_ARM must be one of {', '.join(ARMS)}, not {arm!r}")
    if ARMS[arm] is None:
        return prompt
    if ARMS[arm] != kind:
        raise ArmError(f"arm {arm} is for {ARMS[arm]} questions, not {kind}")
    if arm == "num11":
        return _replace_once(prompt, NUMERIC_ANSWER_6, NUMERIC_ANSWER_11, arm)
    if arm == "num-oob":
        lower, upper = _template_bounds(question)
        unit = f" {question.unit_of_measure}" if getattr(question, "unit_of_measure", None) else ""
        step = (
            "Before your final answer you also write:\n"
            f"(g) The probability that the outcome is below {lower}{unit}, and the probability that it is above "
            f"{upper}{unit}. Your percentiles must agree with these: if you give more than 10% to the outcome being "
            f"below {lower}{unit}, your Percentile 10 is below it, and likewise at the top."
        )
        return _insert_before(prompt, NUMERIC_LAST, step, arm)
    if arm == "num-neutral":
        new, n_upper = OPEN_UPPER.subn(r"The range shown for this question goes up to \1; the outcome may be above it.", prompt)
        new, n_lower = OPEN_LOWER.subn(r"The range shown for this question starts at \1; the outcome may be below it.", new)
        open_bounds = int(bool(getattr(question, "open_upper_bound", True))) + int(bool(getattr(question, "open_lower_bound", True)))
        if n_upper + n_lower != open_bounds:
            raise ArmError(f"arm {arm}: replaced {n_upper + n_lower} bound sentences, expected {open_bounds}")
        return new
    if arm == "num-logscore":
        return _insert_before(prompt, NUMERIC_LAST, NUMERIC_SCORING, arm)
    if arm == "mc-noquo":
        return _replace_once(prompt, MC_STATUS_QUO, MC_NO_STATUS_QUO, arm)
    if arm == "mc-logscore":
        return _insert_before(prompt, MC_LAST, MC_SCORING, arm)
    raise ArmError(f"arm {arm} has no edit")  # pragma: no cover
