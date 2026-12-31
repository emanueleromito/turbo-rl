from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from turbo_rl.tasks.base import Problem


@dataclass
class Rollout:
    """One answer, with what the trainer needs to learn from it.

    - `problem`: the problem it answers. `group_id`: shared by all answers of one group.
    - `token_ids`, `logprobs`, `text`: the sampled tokens, the engine's log-prob of each, and the
      decoded text.
    - `version`: the weight version that generated it.
    - `finish_reason`: `stop`, `length` (token limit) or `cancelled`.
    - `reward`: set when it is scored. `in_loss`: False leaves it out of training.
    - `score`: the checker's score before the guards, None if it was not scored.
    """

    problem: Problem
    group_id: int
    token_ids: list[int]
    logprobs: list[float]  # engine side, per sampled token
    text: str
    version: int  # weight version that generated it
    finish_reason: str  # 'stop' | 'length' | 'cancelled'
    reward: float | None = None
    in_loss: bool = True
    score: float | None = None


class Engine(Protocol):
    """What an engine must have. Both backends and the cluster engine follow it."""

    max_slots: int

    async def generate(
        self,
        problem: Problem,
        n: int,
        group_id: int,
        seed: int,
        greedy: bool = False,
        max_new_tokens: int | None = None,
    ) -> list[Rollout]:
        """Generate `n` answers to one problem. `greedy` is used for evaluation."""
        ...

    def cancel(self, group_id: int) -> None:
        """Stop a group in flight; `generate` returns soon after. Unfinished siblings come back as
        'cancelled' with the tokens so far, and out of the loss if there are none."""
        ...

    def busy_slots(self) -> int:
        """Decode slots in use now."""
        ...

    def progress(self, group_id: int) -> list[tuple[int, bool]] | None:
        """(tokens so far, finished) per sibling of a group in flight, else None."""
        ...

    def load_weights(self, version: int, weights) -> None:
        """Serve new requests with these weights. Full fine-tuning replaces the old ones; LoRA
        puts the adapter beside them, and running groups finish on their own version."""
        ...

    def unload_version(self, version: int) -> None:
        """Free a LoRA adapter that no running group uses."""
        ...
