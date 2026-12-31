"""Step scheduling: which prompts run, when a step closes, when the trainer works.

Strict mode (`StrictScheduler`): launch `over_request` times the prompts a step needs, keep the
first groups to finish, cancel the others and put their prompts on the long queue, which runs as
a step of its own once it holds a full one. With `tail_fill`, gradients of finished groups are
accumulated while the last ones still decode. With `over_request: 1.0`, `long_queue: false`,
`tail_fill: false` and `straggler_stop: false` this is the plain synchronous loop.

Carry-over mode (`CarryoverScheduler`): a constant number of groups is in flight, the trainer
updates while they decode, and a group too old for the next update is dropped and its prompt run
again.

With `rollout.refill` (DAPO dynamic sampling) both modes drop scored groups whose advantages are
all zero and run other prompts in their place, until the step has `prompts_per_step` groups with
signal or `refill_max_groups` were dropped; past that cap zero groups are trained on as usual.

Both rely only on the Engine and Trainer interfaces. Trainer calls run in one worker thread and
scoring in another, so the event loop (and the engine) keeps going.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

from turbo_rl.buffer import TrajectoryBuffer, group_version
from turbo_rl.engine.base import Rollout
from turbo_rl.tasks.base import Problem
from turbo_rl.trainer.loss import row_weights, step_advantages

POLL_S = 0.1
# Straggler stop (TailRoll): 3 of 4 siblings finished, the others past 128 tokens, and at most
# 5% of the engine's slots stopped per step.
STRAGGLER_DONE_SHARE = 0.75
STRAGGLER_MIN_TOKENS = 128
STRAGGLER_CAP = 0.05


def request_seed(run_seed: int, step: int, index: int) -> int:
    """The sampling seed of one request, from the run seed, the step and its index in the step."""
    digest = hashlib.sha256(f"{run_seed}:{step}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & (2**63 - 1)


@dataclass
class _Run:
    gid: int
    problem: Problem
    version: int  # newest engine version when it was launched
    running: bool = True
    cancelled: bool = False


@dataclass
class StepResult:
    """What a scheduler returns for one step."""

    groups: list[list[Rollout]]  # the groups trained on
    version: int  # trainer version before the update
    train_out: dict
    cancelled_groups: int = 0  # cancelled or finished too late; prompt queued
    tail_filled_groups: int = 0  # accumulated before the last group was scored
    stale_groups: int = 0  # over the version lag; prompt queued
    zero_groups: list[list[Rollout]] = field(default_factory=list)  # refill: dropped, scored
    refill_groups: int = 0  # refill: groups launched beyond the step's batch

    def stats(self) -> dict:
        """The counters that go into `steps.jsonl`."""
        stopped = sum(r.finish_reason == "cancelled" for g in self.groups for r in g)
        return {"cancelled_groups": self.cancelled_groups, "stale_groups": self.stale_groups,
                "tail_filled_groups": self.tail_filled_groups, "stopped_answers": stopped,
                "dropped_zero_groups": len(self.zero_groups),
                "refill_groups": self.refill_groups}


def _flat(groups):
    return [r for g in groups for r in g]


def has_signal(group: list[Rollout], cfg) -> bool:
    """Whether the trainer would forward any answer of this group: in the loss, with tokens and
    a non-zero advantage (the advantages the trainer gets, so loss shaping counts)."""
    adv = step_advantages(group, cfg)
    return any(a != 0 and r.in_loss and r.token_ids for r, a in zip(group, adv))


class _Scheduler:
    """What both modes share: launching, scoring, straggler stop, weight sync, saved state."""

    def __init__(self, cfg, engine, trainer, problems, score_group) -> None:
        """`problems` is an iterator of training problems; `score_group(group)` sets the reward
        and `in_loss` of every rollout of a group (blocking, runs in a thread)."""
        self.cfg, self.engine, self.trainer = cfg, engine, trainer
        self.problems, self.score_group = problems, score_group
        self.queue: deque[Problem] = deque()  # prompts to run (again)
        self.open: dict[int, _Run] = {}  # launched, not yet trained on or queued
        self.next_gid = 1  # never reused, so a late cancel cannot hit another group
        self.engine_version = trainer.version
        self._loaded = {trainer.version}
        self._step = self._index = 0
        self._wake = asyncio.Event()
        self._train_pool = ThreadPoolExecutor(1, "train")
        self._score_pool = ThreadPoolExecutor(1, "score")

    def state_dict(self) -> dict:
        """The queue, led by prompts still open: their answers are not saved, so they rerun."""
        problems = [r.problem for r in self.open.values()] + list(self.queue)
        return {"queue": [asdict(p) for p in problems], "next_gid": self.next_gid}

    def load_state_dict(self, state: dict) -> None:
        # `buffer` is there when the run was saved in carry-over mode: run those prompts first
        waiting = [g[0]["problem"] for g in state.get("buffer", [])]
        self.queue = deque(Problem(**p) for p in waiting + state["queue"])
        self.next_gid = state["next_gid"]

    def close(self) -> None:
        self._cancel(list(self.open.values()))
        self._train_pool.shutdown(wait=False, cancel_futures=True)
        self._score_pool.shutdown(wait=False, cancel_futures=True)

    # -- groups ------------------------------------------------------------------------------

    def _begin(self, step: int) -> None:
        self._step, self._index = step, 0

    def _open(self, problem: Problem) -> tuple[_Run, int]:
        """A new group and its seed."""
        run = _Run(self.next_gid, problem, self.engine_version)
        seed = request_seed(self.cfg.run.seed, self._step, self._index)
        self.open[run.gid] = run
        self.next_gid += 1
        self._index += 1
        return run, seed

    async def _generate(self, run: _Run, seed: int) -> list[Rollout]:
        try:
            return await self.engine.generate(run.problem, self.cfg.rollout.group_size, run.gid,
                                              seed)
        finally:
            run.running = False

    def _cancel(self, runs: list[_Run]) -> None:
        for run in runs:
            if run.running and not run.cancelled:
                run.cancelled = True
                self.engine.cancel(run.gid)

    def _requeue(self, gids: list[int]) -> None:
        self.queue.extend(self.open.pop(gid).problem for gid in gids)

    async def _score(self, group: list[Rollout]) -> None:
        await asyncio.get_running_loop().run_in_executor(
            self._score_pool, self.score_group, group)

    async def _stop_stragglers(self) -> None:
        left = int(STRAGGLER_CAP * self.engine.max_slots)
        size = self.cfg.rollout.group_size
        while True:
            for run in [r for r in self.open.values() if r.running and not r.cancelled]:
                slow = [n for n, done in self.engine.progress(run.gid) or [] if not done]
                if (0 < len(slow) <= min(left, size * (1 - STRAGGLER_DONE_SHARE))
                        and min(slow) >= STRAGGLER_MIN_TOKENS):
                    self._cancel([run])
                    left -= len(slow)
            await asyncio.sleep(POLL_S)

    # -- training ----------------------------------------------------------------------------

    async def _train(self, rec, fn, groups=None):
        """Run a trainer call (on `groups`, with their advantages) in the training thread."""
        args = ()
        if groups is not None:
            rollouts = _flat(groups)
            weights = row_weights(rollouts, self.cfg)  # None unless loss.aggregation is set
            args = ((rollouts, step_advantages(rollouts, self.cfg))
                    + (() if weights is None else (weights,)))
        with rec.span(0, "train"):
            return await asyncio.get_running_loop().run_in_executor(self._train_pool, fn, *args)

    def _sync(self, rec) -> None:
        with rec.span(0, "sync"):
            # first, so that at most max_version_lag + 1 versions are loaded (one when draining:
            # nothing runs on the current weights any more)
            self._unload(keep_current=not (self.cfg.mode == "carryover"
                                           and self.cfg.train.carryover_drain))
            self.engine.load_weights(self.trainer.version, self.trainer.weights())
            self.engine_version = self.trainer.version
            self._loaded.add(self.engine_version)
            self._unload()

    def _unload(self, keep_current: bool = True) -> None:
        """Unload the old versions that no running group uses."""
        used = {r.version for r in self.open.values() if r.running}
        if keep_current:
            used.add(self.engine_version)
        for version in sorted(self._loaded - used):
            self.engine.unload_version(version)
        self._loaded &= used

    async def _wait(self, timeout: float | None = None) -> None:
        try:
            await asyncio.wait_for(self._wake.wait(), timeout)
        except TimeoutError:
            pass
        self._wake.clear()


class StrictScheduler(_Scheduler):
    """`mode: strict`. Every answer in a step comes from the current weights."""

    def _next_batch(self) -> list[Problem]:
        r = self.cfg.rollout
        need, n = r.prompts_per_step, math.ceil(r.prompts_per_step * r.over_request)
        if r.long_queue:
            if len(self.queue) >= need:
                return [self.queue.popleft() for _ in range(need)]
            return [next(self.problems) for _ in range(n)]
        # no long queue: cancelled prompts simply go first in the next step
        return [self.queue.popleft() if self.queue else next(self.problems) for _ in range(n)]

    def _refill_problem(self) -> Problem:
        # with the long queue, queued prompts wait for a step of their own
        if self.queue and not self.cfg.rollout.long_queue:
            return self.queue.popleft()
        return next(self.problems)

    async def run_step(self, step: int, rec) -> StepResult:
        """Run one step: generate, score, train, sync."""
        self._begin(step)
        r = self.cfg.rollout
        need, version = r.prompts_per_step, self.trainer.version
        opened = [self._open(p) for p in self._next_batch()]
        runs = [run for run, _ in opened]
        kept: dict[int, list[Rollout]] = {}
        scored: list[list[Rollout]] = []
        zero: dict[int, list[Rollout]] = {}  # refill: dropped groups
        count = {"waiting": len(runs), "extra": 0}  # refill: launched, not yet scored
        start = rec.clock()

        def close() -> None:
            rec.interval(0, "generate", start, rec.clock())
            self._cancel(runs)

        async def run_group(run: _Run, seed: int) -> None:
            group = await self._generate(run, seed)
            if len(kept) == need:
                return  # the step is closed
            kept[run.gid] = group
            if len(kept) == need:
                close()
            await self._score(group)
            scored.append(group)
            self._wake.set()

        async def refill_group(run: _Run, seed: int) -> None:
            """The step closes on scored groups with signal, not on generated ones."""
            group = await self._generate(run, seed)
            if len(scored) == need:
                return
            await self._score(group)
            if len(scored) == need:
                return  # closed while this one was scored
            count["waiting"] -= 1
            if len(zero) < r.refill_max_groups and not has_signal(group, self.cfg):
                zero[run.gid] = group
                if len(scored) + count["waiting"] < need:
                    count["waiting"] += 1
                    count["extra"] += 1
                    new, new_seed = self._open(self._refill_problem())
                    runs.append(new)
                    await refill_group(new, new_seed)
                return
            kept[run.gid] = group
            scored.append(group)
            self._wake.set()
            if len(scored) == need:
                close()

        fn = refill_group if r.refill else run_group
        work = [asyncio.ensure_future(fn(run, seed)) for run, seed in opened]
        if self.cfg.train.tail_fill:
            work.append(asyncio.ensure_future(self._tail_fill(scored, rec)))
        watch = [asyncio.ensure_future(self._stop_stragglers())
                 ] if self.cfg.rollout.straggler_stop else []
        try:
            early = (await _first_error(work + watch, work))[-1]
        finally:
            for t in work + watch:
                t.cancel()
        groups = [kept[run.gid] for run in runs if run.gid in kept]
        if self.cfg.train.tail_fill:
            out = await self._train(rec, self.trainer.finish_step)
        else:
            early = 0
            out = await self._train(rec, self.trainer.step, groups)
        for gid in [*kept, *zero]:
            del self.open[gid]
        late = list(self.open)
        self._requeue(late)
        self._sync(rec)
        return StepResult(groups, version, out, cancelled_groups=len(late),
                          tail_filled_groups=early,
                          zero_groups=[zero[run.gid] for run in runs if run.gid in zero],
                          refill_groups=count["extra"])

    async def _tail_fill(self, scored: list, rec) -> int:
        """Accumulate gradients on scored groups, starting once half of them are there and fewer
        than half the slots are busy. Returns how many went in before the last was scored."""
        need, trained, early = self.cfg.rollout.prompts_per_step, 0, 0
        while len(scored) < need and (len(scored) < need / 2
                                      or self.engine.busy_slots() >= self.engine.max_slots / 2):
            await self._wait(POLL_S)
        while trained < need:
            new = scored[trained:]
            if not new:
                await self._wait()
                continue
            trained += len(new)
            if trained < need:
                early = trained
            await self._train(rec, self.trainer.accumulate, new)
        return early


async def _first_error(tasks: list, wanted: list) -> list:
    """Results of `wanted`, or the first exception of any of `tasks`."""
    result = asyncio.gather(*wanted)
    pending = {result, *(t for t in tasks if t not in wanted)}
    done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
    for t in done - {result}:
        result.cancel()
        t.result()
    return result.result()


class CarryoverScheduler(_Scheduler):
    """`mode: carryover`. Slow answers keep decoding and join a later step."""

    def __init__(self, *args) -> None:
        super().__init__(*args)
        self.buffer = TrajectoryBuffer()
        r = self.cfg.rollout
        self.need = r.prompts_per_step
        self.in_flight = math.ceil(r.prompts_per_step * r.over_request)
        self._tasks: set[asyncio.Task] = set()
        self._error: BaseException | None = None
        self._stale = 0
        self._refill = False  # new groups are launched only while a step runs
        self._zero: list[list[Rollout]] = []  # rollout.refill: dropped since the last batch
        self._closing = False  # drain(): cancelled groups keep their prompts

    def state_dict(self) -> dict:
        """The queue, and the scored groups: those waiting in the buffer (`buffer`) and those
        refill dropped since the last batch (`zero`), as plain dicts.

        Not exact: answers still being written or scored are lost, and their prompts are
        generated again from the first token, with a new seed and the weights of the checkpoint.
        Which groups finish first depends on timing, so a carry-over run is not repeatable even
        without a stop. On several GPUs a saved answer may be trained on another GPU than the one
        that wrote it."""
        waiting = {g[0].group_id for g in self.buffer.groups}
        problems = ([r.problem for gid, r in self.open.items() if gid not in waiting]
                    + list(self.queue))
        return {"queue": [asdict(p) for p in problems], "next_gid": self.next_gid,
                "buffer": [[asdict(r) for r in g] for g in self.buffer.groups],
                "zero": [[asdict(r) for r in g] for g in self._zero]}

    def load_state_dict(self, state: dict) -> None:
        """Into a new scheduler, after the trainer has loaded its state. A saved group that is
        now too old, or not of `rollout.group_size`, is not kept: its prompt is queued."""

        def restore(group: list[dict]) -> list[Rollout]:
            return [Rollout(**{**r, "problem": Problem(**r["problem"])}) for r in group]

        self.next_gid = state["next_gid"]
        again = []
        for group in map(restore, state.get("buffer", [])):
            version = group_version(group)
            if version < self._oldest() or len(group) != self.cfg.rollout.group_size:
                again.append(group[0].problem)
                continue
            gid = group[0].group_id
            self.open[gid] = _Run(gid, group[0].problem, version, running=False)
            self.buffer.add(group)
        self._zero = [restore(g) for g in state.get("zero", [])]
        self.queue = deque(again + [Problem(**p) for p in state["queue"]])

    def _oldest(self) -> int:
        return self.trainer.version - self.cfg.train.max_version_lag

    def _room(self) -> bool:
        running = sum(r.running for r in self.open.values())
        if self.cfg.train.carryover_drain:
            # every running group finishes on the current weights and waits in the buffer for
            # the next step: more than one step's worth would go stale
            return running < self.in_flight and len(self.open) < 2 * self.need
        return running < self.in_flight

    def _fill(self) -> None:
        while self._refill and self._room():
            run, seed = self._open(self.queue.popleft() if self.queue else next(self.problems))
            task = asyncio.ensure_future(self._run_group(run, seed))
            self._tasks.add(task)
            task.add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception():
            self._error = task.exception()
        self._wake.set()

    async def _run_group(self, run: _Run, seed: int) -> None:
        group = await self._generate(run, seed)
        if self._closing and run.cancelled:
            self._requeue([run.gid])  # a cut-off answer is not trained on: run the prompt again
            return
        self._fill()
        await self._score(group)
        if group_version(group) < self._oldest():
            self._drop([run.gid])
        elif (self.cfg.rollout.refill and not self._closing
              and len(self._zero) < self.cfg.rollout.refill_max_groups
              and not has_signal(group, self.cfg)):
            del self.open[run.gid]  # prompt used up; a new group takes its place
            self._zero.append(group)
            self._fill()
        else:
            self.buffer.add(group)

    def _drop(self, gids: list[int]) -> None:
        self._stale += len(gids)
        self._requeue(gids)

    async def run_step(self, step: int, rec) -> StepResult:
        """Run one step: wait for enough scored groups, train, sync."""
        self._begin(step)
        self._closing = False  # run.steps may be raised after drain()
        need, start, self._stale, self._refill = (self.cfg.rollout.prompts_per_step, rec.clock(),
                                                  0, True)
        self._fill()
        watch = None
        if self.cfg.rollout.straggler_stop:
            watch = asyncio.ensure_future(self._stop_stragglers())
            watch.add_done_callback(self._task_done)
        try:
            while len(self.buffer) < need:
                await self._wait()
                if self._error:
                    raise self._error
            groups, version = self.buffer.take(need), self.trainer.version
            zero, self._zero = self._zero, []
            for g in groups:
                del self.open[g[0].group_id]
            drain = self.cfg.train.carryover_drain
            self._refill = not drain  # drain: what runs now is the next step's batch
            out = await self._train(rec, self.trainer.step, groups)
        finally:
            self._refill = False
            if watch:
                watch.cancel()
        await self._drop_stale()
        if drain:
            await self._finish_running()
        self._sync(rec)
        rec.interval(0, "generate", start, rec.clock())
        return StepResult(groups, version, out, stale_groups=self._stale, zero_groups=zero,
                          refill_groups=len(zero))

    async def _drop_stale(self) -> None:
        """Queue again the prompts of groups too old for the next update. Those still running
        are cancelled: they could only finish to be dropped."""
        oldest = self._oldest()
        self._drop([g[0].group_id for g in self.buffer.drop_older(oldest)])
        old = [r for r in self.open.values() if r.running and r.version < oldest]
        self._cancel(old)
        while any(r.running for r in old):
            await self._wait()
            if self._error:
                raise self._error

    async def _finish_running(self) -> None:
        """Wait until every launched group is scored; nothing new is launched meanwhile."""
        while self._tasks:
            await self._wait()
            if self._error:
                raise self._error

    async def drain(self) -> None:
        """Stop every running group and put its prompt back on the queue."""
        self._closing = True
        await asyncio.sleep(0)  # the engine ignores a cancel for a group it has not seen yet
        self._cancel(list(self.open.values()))
        while self._tasks:
            await self._wait()
