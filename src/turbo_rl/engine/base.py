from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from turbo_rl.tasks.base import Problem


@dataclass
class Rollout:
    problem: Problem
    group_id: int
    token_ids: list[int]
    logprobs: list[float]  # engine side, per sampled token
    text: str
    version: int  # weight version that generated it
    finish_reason: str  # 'stop' | 'length' | 'cancelled'
    reward: float | None = None
    in_loss: bool = True


class Engine(Protocol):
    max_slots: int

    async def generate(
        self,
        problem: Problem,
        n: int,
        group_id: int,
        seed: int,
        greedy: bool = False,
        max_new_tokens: int | None = None,
    ) -> list[Rollout]: ...

    def cancel(self, group_id: int) -> None:
        """Stop a group in flight; `generate` returns soon after. Unfinished siblings come back as
        'cancelled' with the tokens so far, and out of the loss if there are none."""
        ...

    def busy_slots(self) -> int: ...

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
