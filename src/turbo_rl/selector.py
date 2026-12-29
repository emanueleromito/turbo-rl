"""Prompt selectors: which problems of the training order are run.

A bucket is (task, difficulty, language). `TrainSampler` keeps each problem with its bucket's
weight as probability.

`Selector` (`tasks.selector: adaptive`) keeps a moving average of the share of groups in which
every answer got the same reward; a bucket's weight is 1 minus that share, with a floor so that
every bucket is still revisited.

`Curriculum` (`tasks.selector: curriculum`) keeps the pass rates of the last `window` groups of
each bucket. A bucket whose average is at least `easy` or at most `hard` is gated (weight 0) for
`readmit_after` steps, then runs again with an empty window; at least one bucket always stays
open. With `promote`, a task whose pass rate over all its languages reaches `promote_at` moves to
the next difficulty, if the source can build it. Admitted buckets get the adaptive weight too,
unless `adaptive_weights` is off.
"""

from __future__ import annotations

from collections import deque

SMOOTHING = 0.1
FLOOR = 0.1


def make_selector(cfg):
    """The selector named by `tasks.selector`, or None."""
    kind = cfg.tasks.selector
    return {"adaptive": Selector, "curriculum": Curriculum}[kind](cfg) if kind != "off" else None


class Selector:
    """`tasks.selector: adaptive`. Picks a bucket less often the more its groups all score the
    same."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.share: dict[tuple, float] = {}  # bucket -> average; 0 before the first group

    def update(self, problem, rewards: list[float]) -> None:
        """Count one finished group."""
        bucket = (problem.task, problem.difficulty, problem.language)
        same = float(len(set(rewards)) == 1)
        self.share[bucket] = (1 - SMOOTHING) * self.share.get(bucket, 0.0) + SMOOTHING * same

    def step_done(self) -> None:
        """Called after the groups of each step are counted."""

    def weight(self, bucket: tuple) -> float:
        """The probability of keeping a problem of this bucket."""
        return max(FLOOR, 1 - self.share.get(bucket, 0.0))

    def weights(self) -> dict[tuple, float]:
        """Weight of every bucket seen so far; the others have weight 1."""
        return {b: self.weight(b) for b in self.share}

    def state_dict(self) -> dict:
        """The state, for a checkpoint."""
        return {"share": [[*b, s] for b, s in self.share.items()]}

    def load_state_dict(self, state: dict) -> None:
        """Load a checkpoint's state."""
        self.share = {tuple(b): s for *b, s in state["share"]}


class Curriculum(Selector):
    """`tasks.selector: curriculum`. Pauses buckets that are solved or never solved, and can
    raise the difficulty."""

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self.c = cfg.tasks.curriculum
        self.window: dict[tuple, deque[float]] = {}  # bucket -> pass rates of its last groups
        self.gated: dict[tuple, int] = {}  # bucket -> step it was gated at
        self.level: dict[str, int] = {}  # task -> difficulty it was promoted to
        self.top: set[str] = set()  # tasks the source has no harder level for
        self.steps = 0
        self.langs: dict[str, list[str]] = {}
        self.base: dict[str, int] = {}
        self._can_build = None

    def bind(self, langs: dict[str, list[str]], difficulty: dict[str, int], can_build) -> None:
        """The sampler's tasks, their languages and difficulties; `can_build(task, d)`."""
        self.langs, self.base, self._can_build = langs, difficulty, can_build
        if self.c.promote and not any(d >= 1 for d in difficulty.values()):
            raise ValueError("tasks.curriculum.promote needs a task with tasks.difficulty >= 1 "
                             "(0 is the default config, not a level)")

    def difficulty(self, task: str) -> int:
        """The task's current difficulty."""
        return self.level.get(task, self.base.get(task, 0))

    def _buckets(self) -> list[tuple]:
        return [(t, self.difficulty(t), lang) for t, ls in self.langs.items() for lang in ls]

    def update(self, problem, rewards: list[float]) -> None:
        super().update(problem, rewards)
        bucket = (problem.task, problem.difficulty, problem.language)
        rate = sum(r >= self.c.pass_reward for r in rewards) / len(rewards)
        self.window.setdefault(bucket, deque(maxlen=self.c.window)).append(rate)
        if problem.difficulty == self.difficulty(problem.task) and self._promote(problem.task):
            return
        self._gate(bucket)

    def _promote(self, task: str) -> bool:
        d = self.difficulty(task)
        if not self.c.promote or d < 1 or task in self.top:
            return False
        rates = [x for lang in self.langs.get(task, [])
                 for x in self.window.get((task, d, lang), ())]
        if len(rates) < self.c.min_groups or sum(rates) / len(rates) < self.c.promote_at:
            return False
        if not self._can_build(task, d + 1):
            self.top.add(task)
            return False
        self.level[task] = d + 1
        return True

    def _gate(self, bucket: tuple) -> None:
        w = self.window[bucket]
        if bucket in self.gated or len(w) < self.c.min_groups:
            return
        rate = sum(w) / len(w)
        if self.c.hard < rate < self.c.easy:
            return
        if self.langs:  # keep at least one bucket open, or the sampler finds nothing
            others = [b for b in self._buckets() if b != bucket and b not in self.gated]
            if not others:
                return
        self.gated[bucket] = self.steps

    def step_done(self) -> None:
        self.steps += 1
        for b, at in list(self.gated.items()):
            if self.steps - at >= self.c.readmit_after:
                del self.gated[b]
                self.window.pop(b, None)

    def weight(self, bucket: tuple) -> float:
        """The probability of keeping a problem: 0 while the bucket is paused."""
        if bucket in self.gated:
            return 0.0
        return super().weight(bucket) if self.c.adaptive_weights else 1.0

    def state_dict(self) -> dict:
        return {**super().state_dict(),
                "window": [[*b, list(w)] for b, w in self.window.items()],
                "gated": [[*b, at] for b, at in self.gated.items()],
                "level": dict(self.level), "top": sorted(self.top), "steps": self.steps}

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        n = self.c.window
        self.window = {tuple(b): deque(w, maxlen=n) for *b, w in state["window"]}
        self.gated = {tuple(b): at for *b, at in state["gated"]}
        self.level, self.top, self.steps = dict(state["level"]), set(state["top"]), state["steps"]
