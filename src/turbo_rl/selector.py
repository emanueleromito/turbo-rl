"""Prompt selector: sample less from buckets whose groups give no signal.

A bucket is (task, difficulty, language). It keeps a moving average of the share of groups in
which every answer got the same reward; its sampling weight is 1 minus that share, with a floor
so that every bucket is still revisited. `TrainSampler` applies the weights.
"""

from __future__ import annotations

SMOOTHING = 0.1
FLOOR = 0.1


class Selector:
    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.share: dict[tuple, float] = {}  # bucket -> average; 0 before the first group

    def update(self, problem, rewards: list[float]) -> None:
        """Count one finished group."""
        bucket = (problem.task, problem.difficulty, problem.language)
        same = float(len(set(rewards)) == 1)
        self.share[bucket] = (1 - SMOOTHING) * self.share.get(bucket, 0.0) + SMOOTHING * same

    def weight(self, bucket: tuple) -> float:
        return max(FLOOR, 1 - self.share.get(bucket, 0.0))

    def weights(self) -> dict[tuple, float]:
        """Weight of every bucket seen so far; the others have weight 1."""
        return {b: self.weight(b) for b in self.share}

    def state_dict(self) -> dict:
        return {"share": [[*b, s] for b, s in self.share.items()]}

    def load_state_dict(self, state: dict) -> None:
        self.share = {tuple(b): s for *b, s in state["share"]}
