"""Reward workers: a process pool that scores answers with a per-answer timeout.

A timeout or a checker exception scores 0 and is counted; the first traceback is warned.
On a timeout the pool is replaced at once, since a hung worker cannot be stopped any other way,
and the unfinished answers are submitted again.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import threading
import traceback
import warnings
from multiprocessing.context import TimeoutError as MpTimeout

from turbo_rl.rewards.guards import answer_text, apply_guards
from turbo_rl.tasks.base import Problem


def score_text(source, problem: Problem, text: str, tag_only: bool,
               truncated: bool = False) -> float:
    """Checker score of a reply; with `tag_only`, of the `<answer>` tag text (0 without a tag).
    A source with `takes_truncated` is also told whether the reply hit the token limit."""
    answer = answer_text(text) if tag_only else text.strip()
    if answer is None:
        return 0.0
    if getattr(source, "takes_truncated", False):
        return float(source.score(problem, answer, truncated))
    return float(source.score(problem, answer))


def _warm(source, ready) -> None:
    """Pool initializer: load a source with a slow first use (`warm()`, e.g. verifiers envs),
    then report that the worker has started, with the traceback if `warm()` raised."""
    error = None
    try:
        if hasattr(source, "warm"):
            source.warm()
    except Exception:  # a dying initializer would be respawned forever; the answers fail instead
        error = traceback.format_exc()
    ready.put(error)


def _work(args) -> tuple[float, str | None]:
    """The score, and the traceback if the checker raised."""
    try:
        return score_text(*args), None
    except Exception:
        return 0.0, traceback.format_exc()


class RewardPool:
    """Processes that score answers, each with its own copy of the task source."""

    def __init__(self, source, timeout_s: float, tag_only: bool = True,
                 workers: int | None = None) -> None:
        self.source, self.timeout_s, self.tag_only = source, timeout_s, tag_only
        self.workers = workers or min(4, os.cpu_count() or 1)
        self.timeouts = 0
        self.errors = 0
        self._warned: set[str] = set()  # what has been warned about, once per pool
        self._lock = threading.Lock()  # scoring and evaluation use different threads
        self._pool = self._new_pool()

    def _new_pool(self):
        ctx = mp.get_context("spawn")
        # Every worker starts and loads before the first timed answer: a slow process start would
        # otherwise time out correct answers (a failed load fails the answers)
        ready = ctx.Queue()
        pool = ctx.Pool(self.workers, initializer=_warm, initargs=(self.source, ready))
        for _ in range(self.workers):
            self._warn("warm()", ready.get())
        return pool

    def _warn(self, what: str, error: str | None) -> None:
        """Warn about the first traceback of `what`; later ones are silent."""
        if error and what not in self._warned:
            self._warned.add(what)
            warnings.warn(f"the task's {what} raised (shown once):\n{error}", RuntimeWarning)

    def score(self, items: list[tuple], source=None) -> list[float]:
        """Scores in item order; `source` overrides the pool's (benchmarks in evaluation).
        An item is (problem, text) or (problem, text, truncated); two mean not truncated."""
        with self._lock:
            return self._score(items, source or self.source)

    def _score(self, items, source) -> list[float]:
        args = [(source, p, t, self.tag_only, *cut) for p, t, *cut in items]
        jobs = [self._pool.apply_async(_work, (a,)) for a in args]
        out = []
        for i in range(len(jobs)):
            # every earlier job is done, so a live worker has this one or is about to take it
            try:
                value, error = jobs[i].get(self.timeout_s)
                self.errors += error is not None
                self._warn("score()", error)
            except MpTimeout:
                value = 0.0
                self.timeouts += 1
                # replace the pool now, so that no later answer waits behind the hung one
                self._pool.terminate()
                self._pool = self._new_pool()
                for j in range(i + 1, len(jobs)):
                    if not jobs[j].ready():  # finished scores are kept
                        jobs[j] = self._pool.apply_async(_work, (args[j],))
            out.append(value)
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
    items = [(r.problem, r.text, r.finish_reason == "length") for r in todo]
    for r, score in zip(todo, pool.score(items)):
        r.score = score
        r.reward, r.in_loss = apply_guards(guards, r, score)
    for r in group:
        r.reward = r.reward or 0.0
        r.in_loss = r.in_loss and r.finish_reason != "length" and bool(r.token_ids)
