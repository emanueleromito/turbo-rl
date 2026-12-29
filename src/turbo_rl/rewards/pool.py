"""Reward workers: a process pool that scores answers with a per-answer timeout.

A timeout or a checker exception scores 0 and is counted. After a timeout the pool is replaced,
since a hung worker cannot be stopped any other way.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import threading
from multiprocessing.context import TimeoutError as MpTimeout

from turbo_rl.rewards.guards import answer_text, apply_guards
from turbo_rl.tasks.base import Problem


def score_text(source, problem: Problem, text: str, tag_only: bool) -> float:
    """Checker score of a reply; with `tag_only`, of the `<answer>` tag text (0 without a tag)."""
    answer = answer_text(text) if tag_only else text.strip()
    return 0.0 if answer is None else float(source.score(problem, answer))


def _warm(source, ready) -> None:
    """Pool initializer: load a source with a slow first use (`warm()`, e.g. verifiers envs),
    then report that the worker has started."""
    try:
        if hasattr(source, "warm"):
            source.warm()
    except Exception:  # a dying initializer would be respawned forever; the answers fail instead
        pass
    ready.put(True)


def _work(args) -> tuple[float, bool]:
    try:
        return score_text(*args), False
    except Exception:
        return 0.0, True


class RewardPool:
    """Processes that score answers, each with its own copy of the task source."""

    def __init__(self, source, timeout_s: float, tag_only: bool = True,
                 workers: int | None = None) -> None:
        self.source, self.timeout_s, self.tag_only = source, timeout_s, tag_only
        self.workers = workers or min(4, os.cpu_count() or 1)
        self.timeouts = 0
        self.errors = 0
        self._lock = threading.Lock()  # scoring and evaluation use different threads
        self._pool = self._new_pool()

    def _new_pool(self):
        ctx = mp.get_context("spawn")
        # Every worker starts and loads before the first timed answer: a slow process start would
        # otherwise time out correct answers (a failed load fails the answers)
        ready = ctx.Queue()
        pool = ctx.Pool(self.workers, initializer=_warm, initargs=(self.source, ready))
        for _ in range(self.workers):
            ready.get()
        return pool

    def score(self, items: list[tuple[Problem, str]], source=None) -> list[float]:
        """Scores in item order; `source` overrides the pool's (benchmarks in evaluation)."""
        with self._lock:
            return self._score(items, source or self.source)

    def _score(self, items, source) -> list[float]:
        jobs = [self._pool.apply_async(_work, ((source, p, t, self.tag_only),))
                for p, t in items]
        out, restart = [], False
        for job in jobs:
            try:
                value, failed = job.get(self.timeout_s)
                self.errors += failed
            except MpTimeout:
                value, restart = 0.0, True
                self.timeouts += 1
            out.append(value)
        if restart:
            self._pool.terminate()
            self._pool = self._new_pool()
        return out

    def close(self) -> None:
        """Stop the processes."""
        self._pool.terminate()
        self._pool.join()


def score_group(pool: RewardPool, guards: list, group: list) -> None:
    """Set `reward` and `in_loss` on a finished group. Answers a cluster worker already scored
    keep their reward. A stopped straggler has reward 0 and stays in the loss up to its last
    token; with the `drop_truncated` guard an answer that hit the token limit is not in the loss."""
    todo = [r for r in group if r.reward is None and r.finish_reason != "cancelled"]
    for r, score in zip(todo, pool.score([(r.problem, r.text) for r in todo])):
        r.reward, r.in_loss = apply_guards(guards, r, score)
    for r in group:
        r.reward = r.reward or 0.0
        r.in_loss = r.in_loss and r.finish_reason != "length" and bool(r.token_ids)
