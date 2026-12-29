"""Reward guards. With the defaults:

    paid = (score if working >= min_chars else 0) + (bonus if well-formed and working >= min_chars)

where score is the checker's score of the text in the last `<answer>` tag (0 without one),
"well-formed" is exactly one `<answer>` and one `</answer>` in that order with the reply shorter
than the token limit, and working is the non-space characters before the first `<answer>`.
Replies that hit the token limit are left out of the loss.
"""

from __future__ import annotations

import re
from typing import Protocol

from turbo_rl.engine.base import Rollout

_ANSWER = re.compile(r"<answer>\s?(.*?)\s?</answer>", re.DOTALL)


def answer_text(text: str) -> str | None:
    """Text in the last `<answer>` tag, stripped (Reasoning Gym `extract_answer`), else None."""
    matches = list(_ANSWER.finditer(text.strip()))
    return matches[-1].group(1).strip() if matches else None


def well_formed(text: str) -> bool:
    """Whether the text has exactly one opening and one closing tag, in that order."""
    return (text.count("<answer>") == 1 and text.count("</answer>") == 1
            and text.index("<answer>") < text.index("</answer>"))


def working_chars(text: str) -> int:
    """Characters before the first answer tag, spaces not counted."""
    return len("".join(text.split("<answer>")[0].split()))


class RewardGuard(Protocol):
    """A guard takes an answer and its score, and returns (new score, whether it stays in the
    loss)."""

    def __call__(self, rollout: Rollout, score: float) -> tuple[float, bool]: ...


class AnswerTag:
    """The checker scores only the tag text (see `answer_text`); no tag scores 0."""

    def __call__(self, rollout, score):
        return (score if answer_text(rollout.text) is not None else 0.0), True


class FormatBonus:
    """Adds a bonus to a well-formed answer that is under the token limit."""

    def __init__(self, bonus: float, max_new_tokens: int) -> None:
        self.bonus, self.max_new_tokens = bonus, max_new_tokens

    def __call__(self, rollout, score):
        ok = well_formed(rollout.text) and len(rollout.token_ids) < self.max_new_tokens
        return score + (self.bonus if ok else 0.0), True


class MinWorking:
    """Pays nothing if there is too little text before the answer."""

    def __init__(self, min_chars: int) -> None:
        self.min_chars = min_chars

    def __call__(self, rollout, score):
        return (score if working_chars(rollout.text) >= self.min_chars else 0.0), True


class DropTruncated:
    """Leaves answers that hit the token limit out of the loss."""

    def __call__(self, rollout, score):
        return score, rollout.finish_reason != "length"


def make_guards(rewards_cfg, max_new_tokens: int) -> list:
    """The guards named in `rewards.guards`, in that order."""
    known = {
        "answer_tag": AnswerTag,
        "format_bonus": lambda: FormatBonus(rewards_cfg.format_bonus, max_new_tokens),
        "min_working": lambda: MinWorking(rewards_cfg.min_working_chars),
        "drop_truncated": DropTruncated,
    }
    unknown = [g for g in rewards_cfg.guards if g not in known]
    if unknown:
        raise ValueError(f"unknown reward guards {unknown}; known: {list(known)}")
    return [known[g]() for g in rewards_cfg.guards]


def apply_guards(guards: list, rollout: Rollout, score: float) -> tuple[float, bool]:
    """Run the guards in order. Returns (reward, whether the answer stays in the loss)."""
    reward, keep = score, True
    for g in guards:
        reward, k = g(rollout, reward)
        keep = keep and k
    return reward, keep
