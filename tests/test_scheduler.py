"""Schedulers on a virtual clock with a scripted engine, then with the real trainer."""

import asyncio
import copy
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from conftest import make_model
from turbo_rl.config import Config
from turbo_rl.engine.base import Rollout
from turbo_rl.profiler.events import EventRecorder
from turbo_rl.scheduler import CarryoverScheduler, StrictScheduler, request_seed
from turbo_rl.tasks.base import Problem
from turbo_rl.trainer.ddp import Trainer

SIZE = 4


class VirtualLoop(asyncio.SelectorEventLoop):
    """Time jumps to the next timer. Executor calls run in the loop, `cost[name]` seconds after
    they are submitted, so every run is deterministic."""

    def __init__(self):
        super().__init__()
        self.now, self.cost = 0.0, {}
        select = self._selector.select

        def jump(timeout=None):
            events = select(0)
            if not events:
                assert timeout is not None, "deadlock: nothing left to wait for"
                self.now += timeout
            return events

        self._selector.select = jump

    def time(self):
        return self.now

    def run_in_executor(self, executor, fn, *args):
        future = self.create_future()

        def run():
            try:
                future.set_result(fn(*args))
            except Exception as e:
                future.set_exception(e)

        self.call_later(self.cost.get(getattr(fn, "__name__", ""), 0.0), run)
        return future


class FakeEngine:
    """Each group takes `latency(problem)` seconds, or one latency per sibling if it is a list.
    One token is decoded per 1/`rate` seconds."""

    def __init__(self, latency, max_slots, rate=1):
        self.latency, self.max_slots, self.rate = latency, max_slots, rate
        self.version, self.loaded = 0, {0}
        self.running, self.launched, self.cancelled, self.log = {}, [], [], []

    async def generate(self, problem, n, group_id, seed, greedy=False, max_new_tokens=None):
        assert group_id not in self.launched, "group id reused"
        self.launched.append(group_id)
        lat = self.latency(problem)
        lats = lat if isinstance(lat, list) else [lat] * n
        loop = asyncio.get_running_loop()
        start, stop, version = loop.time(), asyncio.Event(), self.version
        self.running[group_id] = (start, lats, stop)
        try:
            await asyncio.wait_for(stop.wait(), max(lats))
        except TimeoutError:
            pass
        del self.running[group_id]
        assert version in self.loaded, "weights unloaded under a running group"
        spent = loop.time() - start
        return [self._answer(problem, group_id, version, min(x, spent), x <= spent + 1e-6)
                for x in lats]

    def _answer(self, problem, gid, version, latency, done):
        n = int(latency * self.rate) if not done else max(int(latency * self.rate), 1)
        return Rollout(problem, gid, [5] * n, [-1.0] * n, "x", version,
                       "stop" if done else "cancelled", in_loss=n > 0)

    def cancel(self, group_id):
        self.cancelled.append(group_id)
        self.running[group_id][2].set()

    def progress(self, group_id):
        start, lats, _ = self.running[group_id]
        spent = asyncio.get_running_loop().time() - start
        return [(int(min(x, spent) * self.rate), x <= spent + 1e-6) for x in lats]

    def busy_slots(self):
        now = asyncio.get_running_loop().time()
        return sum(now - start < x - 1e-6 for start, lats, _ in self.running.values() for x in lats)

    def load_weights(self, version, weights):
        self.version = version
        self.loaded.add(version)
        self.log.append(set(self.loaded))

    def unload_version(self, version):
        self.loaded.remove(version)


class FakeTrainer:
    def __init__(self):
        self.version, self.calls, self.pending = 0, [], []

    def accumulate(self, rollouts, advantages):
        self.calls.append(("accumulate", asyncio.get_running_loop().time()))
        self.pending += rollouts

    def finish_step(self):
        self.calls.append(("finish_step", asyncio.get_running_loop().time()))
        self.pending = []
        self.version += 1
        return {}

    def step(self, rollouts, advantages):
        self.calls.append(("step", asyncio.get_running_loop().time()))
        self.version += 1
        return {}

    def weights(self):
        return {}


def _problems():
    i = 0
    while True:
        yield Problem("t", i, "en", 0, str(i))
        i += 1


def _score(group):
    for k, r in enumerate(group):
        r.reward = float(k % 2) if r.finish_reason == "stop" else 0.0
        r.in_loss = r.in_loss and r.finish_reason != "length"


def _cfg(mode="strict", need=4, **over):
    rollout = {"group_size": SIZE, "prompts_per_step": need, "over_request": 1.0,
               "long_queue": False}
    train = {"tail_fill": over.pop("tail_fill", False)}
    return Config.model_validate({"mode": mode, "rollout": {**rollout, **over}, "train": train})


def _run(cfg, engine, trainer, steps, cost=None, state=None, problems=None, score=_score):
    """Results of `steps` steps, the scheduler, and the saved state."""
    loop = VirtualLoop()
    loop.cost = cost or {}

    async def main():
        cls = CarryoverScheduler if cfg.mode == "carryover" else StrictScheduler
        sched = cls(cfg, engine, trainer, problems or _problems(), score)
        out = []
        for step in range(1, steps + 1):
            rec = EventRecorder(clock=loop.time)
            rec.begin_step(step)
            out.append(await sched.run_step(step, rec))
            rec.end_step(step)
            out[-1].time = loop.time()
        if cfg.mode == "carryover":
            await sched.drain()
        return out, sched, sched.state_dict()

    try:
        return loop.run_until_complete(main())
    finally:
        loop.close()


def _seeds(result):
    return [g[0].problem.seed for g in result.groups]


# -- strict ----------------------------------------------------------------------------------

def test_all_off_is_the_synchronous_loop():
    trainer = FakeTrainer()
    engine = FakeEngine(lambda p: 1 + p.seed % 3, 16)
    out, _, state = _run(_cfg(), engine, trainer, 3)
    assert [_seeds(r) for r in out] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    assert [c for c, _ in trainer.calls] == ["step"] * 3
    assert engine.cancelled == [] and state["queue"] == []
    assert [r.version for r in out] == [0, 1, 2]


def test_aggregation_weights_reach_the_trainer():
    """Default: two arguments, as before; with `loss.aggregation` the per-answer weights too."""

    class Recording(FakeTrainer):
        def step(self, rollouts, advantages, weights=None):
            self.got = (advantages, weights)
            return super().step(rollouts, advantages)

    plain, weighted = Recording(), Recording()
    _run(_cfg(), FakeEngine(lambda p: 2, 16), plain, 1)
    cfg = _cfg()
    cfg.loss.aggregation = "sequence"
    cfg.loss.scale_rewards = "none"
    _run(cfg, FakeEngine(lambda p: 2, 16), weighted, 1)
    assert plain.got[1] is None
    adv, w = weighted.got
    assert w == [0.5] * len(w)  # every answer has 2 tokens
    assert adv == pytest.approx([-0.5, 0.5] * (len(adv) // 2))  # rewards 0 1 0 1, no std


def test_over_request_long_queue_trains_every_prompt_once():
    # every fifth prompt is slow, so each over-requested step cancels exactly it
    engine = FakeEngine(lambda p: 50 if p.seed % 5 == 0 else 1 + p.seed % 5, 20)
    out, _, state = _run(_cfg(over_request=1.25, long_queue=True), engine, FakeTrainer(), 5)
    assert [r.cancelled_groups for r in out] == [1, 1, 1, 1, 0]
    assert _seeds(out[4]) == [0, 5, 10, 15]  # the long queue runs as one step
    assert [r.time for r in out] == [5, 10, 15, 20, 70]
    trained = [s for r in out for s in _seeds(r)]
    assert sorted(trained) == list(range(20)) and state["queue"] == []


def test_over_request_without_long_queue_keeps_cancelled_prompts():
    engine = FakeEngine(lambda p: 50 if p.seed == 0 else 1 + p.seed % 5, 20)
    out, _, state = _run(_cfg(over_request=1.25), engine, FakeTrainer(), 6)
    trained = [s for r in out for s in _seeds(r)]
    left = [p["seed"] for p in state["queue"]]
    assert len(trained) == 24 and sorted(trained + left) == list(range(25))


def test_groups_finishing_together_close_the_step_once():
    out, _, state = _run(_cfg(over_request=1.5, long_queue=True),
                         FakeEngine(lambda p: 1, 24), FakeTrainer(), 1)
    assert len(out[0].groups) == 4 and len(state["queue"]) == 2


def test_tail_fill_waits_for_half_the_groups_and_free_slots():
    trainer = FakeTrainer()
    engine = FakeEngine(lambda p: [1, 2, 3, 10][p.seed], 16)
    out, _, _ = _run(_cfg(tail_fill=True), engine, trainer, 1)
    times = [t for c, t in trainer.calls if c == "accumulate"]
    # at t=2 half the groups are there but 8 of 16 slots are busy; at t=3 only 4 are
    assert all(t == pytest.approx(3, abs=0.2) for t in times[:-1]) and len(times) > 1
    assert times[-1] == pytest.approx(10)
    assert [c for c, _ in trainer.calls if c != "accumulate"] == ["finish_step"]
    assert trainer.calls[-1][0] == "finish_step"
    assert out[0].stats()["tail_filled_groups"] == 3


def test_tail_fill_starts_late_when_slots_stay_busy():
    trainer = FakeTrainer()
    _run(_cfg(tail_fill=True), FakeEngine(lambda p: 5, 16), trainer, 1)
    assert all(t == pytest.approx(5) for _, t in trainer.calls)


def test_straggler_stop():
    # 40 slots: at most 2 answers may be stopped in the step
    slow = {0: [1, 1, 1, 90], 1: [1, 1, 90, 90], 2: [1, 1, 1, 80], 3: [1, 1, 1, 60]}
    engine = FakeEngine(lambda p: slow[p.seed], 40)
    out, _, _ = _run(_cfg(straggler_stop=True), engine, FakeTrainer(), 1)
    assert engine.cancelled == [], "under 128 tokens nothing is stopped"
    engine = FakeEngine(lambda p: slow[p.seed], 40, rate=10)
    out, _, _ = _run(_cfg(straggler_stop=True), engine, FakeTrainer(), 1)
    assert engine.cancelled == [1, 3]  # group 2 has two open siblings; the cap stops group 4
    assert out[0].stats()["stopped_answers"] == 2 and len(out[0].groups) == 4
    stopped = [r for g in out[0].groups for r in g if r.finish_reason == "cancelled"]
    assert len(stopped) == 2  # trained on up to their last token, with reward 0
    assert all(r.reward == 0 and r.in_loss and r.token_ids for r in stopped)
    _run(_cfg(), engine := FakeEngine(lambda p: slow[p.seed], 40, rate=10), FakeTrainer(), 1)
    assert engine.cancelled == []  # off by default


def test_errors_stop_the_step():
    class Broken(FakeEngine):
        async def generate(self, problem, n, *args, **kw):
            if problem.seed == 2:
                raise RuntimeError("engine died")
            return await super().generate(problem, n, *args, **kw)

    for cfg in (_cfg(tail_fill=True, straggler_stop=True), _cfg("carryover")):
        with pytest.raises(RuntimeError, match="engine died"):
            _run(cfg, Broken(lambda p: 5, 16), FakeTrainer(), 1)


def test_saved_queue_continues():
    engine = FakeEngine(lambda p: 50 if p.seed == 0 else 1, 20)
    _, sched, state = _run(_cfg(over_request=1.25, long_queue=True), engine, FakeTrainer(), 1)
    sched.load_state_dict(state)
    assert [p.seed for p in sched.queue] == [0] and sched.queue[0] == next(_problems())
    assert sched.next_gid == state["next_gid"] == 6


def test_request_seed():
    assert request_seed(1, 2, 3) == request_seed(1, 2, 3) != request_seed(1, 2, 4)
    assert 0 <= request_seed(1, 2, 3) < 2**63


# -- refill ----------------------------------------------------------------------------------

def _zero_every_third(group):
    """Every third prompt: all answers get the same reward, so the group has no signal."""
    _score(group)
    if group[0].problem.seed % 3 == 0:
        for r in group:
            r.reward = 0.0


def _saved_seeds(state, key):
    """Seeds of the scored groups a carry-over state holds under `key`."""
    return [g[0]["problem"]["seed"] for g in state.get(key, [])]


def _accounted(out, state):
    """Seeds trained, dropped, buffered and queued: each prompt exactly once, none lost."""
    seen = [s for r in out for s in _seeds(r)]
    seen += [g[0].problem.seed for r in out for g in r.zero_groups]
    seen += _saved_seeds(state, "buffer") + _saved_seeds(state, "zero")
    seen += [p["seed"] for p in state["queue"]]
    return len(seen) == len(set(seen)) and sorted(seen) == list(range(len(seen)))


def test_refill_off_by_default_changes_nothing():
    assert Config().rollout.refill is False
    assert Config().rollout.refill_max_groups == 64
    engine = FakeEngine(lambda p: 1 + p.seed % 3, 16)
    out, _, _ = _run(_cfg(), engine, FakeTrainer(), 3, score=_zero_every_third)
    assert [_seeds(r) for r in out] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    assert all(r.zero_groups == [] and r.refill_groups == 0 for r in out)
    assert out[0].stats()["dropped_zero_groups"] == 0 and out[0].stats()["refill_groups"] == 0


def test_strict_refill_fills_the_step_with_signal():
    engine = FakeEngine(lambda p: 1, 16)
    out, _, state = _run(_cfg(refill=True), engine, FakeTrainer(), 3, score=_zero_every_third)
    assert [_seeds(r) for r in out] == [[1, 2, 4, 5], [7, 8, 10, 11], [13, 14, 16, 17]]
    assert [[g[0].problem.seed for g in r.zero_groups] for r in out] == [
        [0, 3], [6, 9], [12, 15]]
    assert [r.refill_groups for r in out] == [2, 2, 2]
    assert [r.time for r in out] == [2, 4, 6]  # each refill round waits for a scored group
    assert _accounted(out, state)


def test_refill_cap_trains_on_zero_groups_past_it():
    def no_signal(group):
        for r in group:
            r.reward = 0.0

    engine = FakeEngine(lambda p: 1, 16)
    for mode in ("strict", "carryover"):
        cfg = _cfg(mode, refill=True, refill_max_groups=2, over_request=1.5)
        out, _, _ = _run(cfg, engine, FakeTrainer(), 2, score=no_signal)
        assert [len(r.groups) for r in out] == [4, 4]  # the step closes anyway
        assert all(r.stats()["dropped_zero_groups"] <= 2 for r in out)
        assert out[0].stats()["dropped_zero_groups"] == 2
        engine = FakeEngine(lambda p: 1, 16)
    cfg = _cfg(refill=True, refill_max_groups=0)
    out, _, _ = _run(cfg, FakeEngine(lambda p: 1, 16), FakeTrainer(), 1, score=no_signal)
    assert _seeds(out[0]) == [0, 1, 2, 3] and out[0].zero_groups == []


@pytest.mark.parametrize("long_queue", [False, True])
def test_strict_refill_with_over_request_and_tail_fill(long_queue):
    engine = FakeEngine(lambda p: 50 if p.seed % 5 == 0 else 1 + p.seed % 4, 20)
    trainer = FakeTrainer()
    cfg = _cfg(refill=True, over_request=1.5, long_queue=long_queue, tail_fill=True)
    out, _, state = _run(cfg, engine, trainer, 6, score=_zero_every_third)
    for r in out:
        assert len(r.groups) == 4
        assert all(g[0].problem.seed % 3 for g in r.groups)  # no zero group trained
    assert sum(len(r.zero_groups) for r in out) >= 1
    assert _accounted(out, state)
    assert [c for c, _ in trainer.calls if c != "accumulate"] == ["finish_step"] * 6


def test_carryover_refill():
    engine = FakeEngine(lambda p: 2 + p.seed % 3, 24)
    cfg = _cfg("carryover", refill=True, over_request=1.5)
    out, _, state = _run(cfg, engine, FakeTrainer(), 5, cost={"step": 1},
                         score=_zero_every_third)
    for r in out:
        assert len(r.groups) == 4 and all(g[0].problem.seed % 3 for g in r.groups)
    assert sum(len(r.zero_groups) for r in out) >= 5
    assert all(r.refill_groups == len(r.zero_groups) for r in out)
    # `zero`: dropped after the last batch was taken, they go in the next step's record
    assert _accounted(out, state)


# -- carry-over ------------------------------------------------------------------------------

def test_carryover_trains_while_decoding_and_requeues_stale_groups():
    # prompt 0 needs far longer than one update, whenever it runs
    engine = FakeEngine(lambda p: 40 if p.seed == 0 else 2 + p.seed % 3, 24)
    trainer = FakeTrainer()
    steps = 8
    out, _, state = _run(_cfg("carryover", over_request=1.5), engine, trainer, steps,
                         cost={"step": 1})
    assert [r.version for r in out] == list(range(steps))
    for r in out:
        assert len(r.groups) == 4
        assert all(r.version - x.version in (0, 1) for g in r.groups for x in g)
    assert any(x.version < r.version for r in out for g in r.groups for x in g)
    assert sum(r.stale_groups for r in out) >= 1
    trained = [s for r in out for s in _seeds(r)]
    left = [p["seed"] for p in state["queue"]]
    seen = trained + left + _saved_seeds(state, "buffer")
    assert len(set(seen)) == len(seen) and sorted(seen) == list(range(len(seen)))
    assert 0 in left
    assert all(len(v) <= 2 for v in engine.log)  # never more than two weight versions


def test_carryover_drain_serves_one_version_at_a_time():
    engine = FakeEngine(lambda p: 40 if p.seed == 0 else 2 + p.seed % 3, 24)
    versions = []
    generate = engine.generate

    async def spy(problem, *args, **kw):
        versions.append(engine.version)
        return await generate(problem, *args, **kw)

    engine.generate = spy
    cfg = _cfg("carryover", over_request=1.5)
    cfg.train.carryover_drain = True
    steps = 6
    out, _, state = _run(cfg, engine, FakeTrainer(), steps, cost={"step": 1})
    assert [r.version for r in out] == list(range(steps))
    assert all(len(v) == 1 for v in engine.log)  # the old weights are gone before the new load
    assert sum(r.stale_groups for r in out) == 0
    assert all(r.version - x.version in (0, 1) for r in out for g in r.groups for x in g)
    trained = [s for r in out for s in _seeds(r)]
    assert 0 in trained  # the long group is waited for, not cancelled
    seen = trained + [p["seed"] for p in state["queue"]]
    assert len(set(seen)) == len(seen)


def test_carryover_goes_on_after_drain():
    """run.steps raised during the last step: run_step is called again after drain()."""
    engine = FakeEngine(lambda p: 2 + p.seed % 3, 24)
    launched = []
    generate = engine.generate

    async def spy(problem, *args, **kw):
        launched.append(problem.seed)
        return await generate(problem, *args, **kw)

    engine.generate = spy
    cfg = _cfg("carryover", refill=True, over_request=1.5)
    loop = VirtualLoop()
    loop.cost = {"step": 1}

    async def main():
        sched = CarryoverScheduler(cfg, engine, FakeTrainer(), _problems(), _zero_every_third)
        out = [await sched.run_step(1, EventRecorder(clock=loop.time))]
        await sched.drain()
        drained, first_new = [p.seed for p in sched.queue], sched.next_gid
        for step in (2, 3, 4):
            out.append(await sched.run_step(step, EventRecorder(clock=loop.time)))
        await sched.drain()
        return out, drained, first_new

    try:
        out, drained, first_new = loop.run_until_complete(main())
    finally:
        loop.close()
    assert drained and all(launched.count(s) >= 2 for s in drained)
    assert all(x.finish_reason == "stop" for r in out for g in r.groups for x in g)
    # refill is on again: no group launched after drain() is trained on without signal
    assert all(g[0].problem.seed % 3 for r in out for g in r.groups
               if g[0].group_id >= first_new)


def test_carryover_trains_stopped_stragglers_after_drain():
    """A straggler stop after drain() is not a drain cancel: the group is trained on."""
    # 80 slots: at most 4 answers are stopped in a step
    engine = FakeEngine(lambda p: [1, 1, 1, 30], 80, rate=10)
    cfg = _cfg("carryover", straggler_stop=True)
    loop = VirtualLoop()
    loop.cost = {"step": 1}

    async def main():
        sched = CarryoverScheduler(cfg, engine, FakeTrainer(), _problems(), _score)
        await sched.run_step(1, EventRecorder(clock=loop.time))
        await sched.drain()
        out = await sched.run_step(2, EventRecorder(clock=loop.time))
        await sched.drain()
        return out

    try:
        out = loop.run_until_complete(main())
    finally:
        loop.close()
    assert out.stats()["stopped_answers"] == 4


def test_carryover_refills_during_the_update():
    engine = FakeEngine(lambda p: 1 + p.seed % 4, 24)
    launches = []
    generate = engine.generate

    async def spy(problem, *args, **kw):
        launches.append(asyncio.get_running_loop().time())
        return await generate(problem, *args, **kw)

    engine.generate = spy
    trainer = FakeTrainer()
    _run(_cfg("carryover", over_request=1.5), engine, trainer, 2, cost={"step": 3})
    # `calls` holds the end of each 3 s update
    first_end = trainer.calls[0][1]
    assert any(first_end - 3 < t < first_end for t in launches)


# -- carry-over checkpoints ------------------------------------------------------------------

def _save_between_steps(cfg, loop, problems):
    """One step, then the state as a checkpoint takes it (no drain), and the trainer."""
    # the first 12 prompts finish at once: 4 are trained on, the rest wait in the buffer
    engine = FakeEngine(lambda p: 1 if p.seed < 12 else 50, 80)
    trainer = FakeTrainer()

    async def main():
        sched = CarryoverScheduler(cfg, engine, trainer, problems, _score)
        out = await sched.run_step(1, EventRecorder(clock=loop.time))
        state = sched.state_dict()
        await sched.drain()
        return out, state

    out, state = loop.run_until_complete(main())
    return out, state, trainer


def test_carryover_state_keeps_the_buffered_answers(tmp_path):
    cfg = _cfg("carryover", over_request=3.0)
    loop, problems, launched = VirtualLoop(), _problems(), []
    loop.cost = {"step": 1}
    try:
        first, state, trainer = _save_between_steps(cfg, loop, problems)
        torch.save(state, tmp_path / "s.pt")
        state = torch.load(tmp_path / "s.pt", weights_only=True)
        saved = copy.deepcopy(state["buffer"])
        assert len(saved) == 8

        engine = FakeEngine(lambda p: 2, 80)
        engine.load_weights(trainer.version, {})
        generate = engine.generate

        async def spy(problem, *args, **kw):
            launched.append(problem.seed)
            return await generate(problem, *args, **kw)

        engine.generate = spy

        async def resume():
            sched = CarryoverScheduler(cfg, engine, trainer, problems, _score)
            sched.load_state_dict(state)
            out = await sched.run_step(2, EventRecorder(clock=loop.time))
            await sched.drain()
            return out, sched.state_dict()

        second, end = loop.run_until_complete(resume())
    finally:
        loop.close()
    # trained first, as saved: token ids, logprobs, rewards and versions included
    assert [[asdict(r) for r in g] for g in second.groups] == saved[:4]
    assert all(r.version == 0 for g in second.groups for r in g)
    assert launched and not set(launched) & set(_saved_seeds(state, "buffer"))
    assert _accounted([first, second], end)


def test_carryover_state_on_changed_settings():
    cfg = _cfg("carryover", over_request=3.0)
    loop = VirtualLoop()
    loop.cost = {"step": 1}
    try:
        _, state, trainer = _save_between_steps(cfg, loop, _problems())
    finally:
        loop.close()
    buffered = _saved_seeds(state, "buffer")
    queued = [p["seed"] for p in state["queue"]]
    assert buffered and queued and not set(buffered) & set(queued)

    def load(cls, cfg, state):
        sched = cls(cfg, FakeEngine(lambda p: 1, 80), trainer, _problems(), _score)
        sched.load_state_dict(state)
        sched.close()
        return sched

    old = cfg.model_copy(deep=True)
    old.train.max_version_lag = 0
    size = cfg.model_copy(deep=True)
    size.rollout.group_size = 2
    for changed, cls in ((old, CarryoverScheduler), (size, CarryoverScheduler),
                         (_cfg(), StrictScheduler)):
        sched = load(cls, changed, state)
        assert [p.seed for p in sched.queue] == buffered + queued and not sched.open
    # a state saved without the buffered groups
    plain = {"queue": state["queue"], "next_gid": state["next_gid"]}
    sched = load(CarryoverScheduler, cfg, plain)
    assert [p.seed for p in sched.queue] == queued and len(sched.buffer) == 0


def test_carryover_state_after_drain_holds_no_cut_off_answer():
    cfg = _cfg("carryover", over_request=3.0, refill=True)
    engine = FakeEngine(lambda p: 1 if p.seed < 12 else 50, 80)
    _, _, state = _run(cfg, engine, FakeTrainer(), 1, cost={"step": 3},
                       score=_zero_every_third)
    assert engine.cancelled and state["buffer"]
    saved = state["buffer"] + state["zero"]
    assert all(r["finish_reason"] == "stop" for g in saved for r in g)


# -- real trainer ----------------------------------------------------------------------------

def test_tail_fill_update_equals_a_normal_step(tokenizer):
    """Same groups, same weights after the update, accumulated in pieces or not."""
    base = make_model(tokenizer)
    text = [tokenizer.encode(x) for x in ("one two", "three", "4 5 6 7", "eight nine")]

    def answers(problem, gid, version):
        return [Rollout(problem, gid, ids, [-5.0] * len(ids), "", version, "stop")
                for ids in text[gid % 4:] + text[: gid % 4]]

    class Engine(FakeEngine):
        async def generate(self, problem, n, group_id, *args, **kw):
            await super().generate(problem, n, group_id, *args, **kw)
            return answers(problem, group_id, self.version)

    weights, pieces = [], []
    for tail in (False, True):
        cfg = _cfg(tail_fill=tail)
        cfg.train.learning_rate = 1e-2
        cfg.train.micro_batch = 1  # same forward batches both ways: bf16 rounding depends on them
        trainer = Trainer(cfg, tokenizer, model=copy.deepcopy(base))
        spy = SimpleNamespace(sizes=[])
        accumulate = trainer.accumulate

        def counted(*args, spy=spy, accumulate=accumulate):
            spy.sizes.append(len(args[0]) // SIZE)
            return accumulate(*args)

        trainer.accumulate = counted
        out, _, _ = _run(cfg, Engine(lambda p: [1, 2, 3, 10][p.seed % 4], 16), trainer, 2)
        pieces.append((spy.sizes, out[0].stats()["tail_filled_groups"]))
        weights.append({k: v.clone() for k, v in trainer.model.state_dict().items()})
    assert pieces == [([4, 4], 0), ([2, 1, 1] * 2, 3)]  # groups per call
    start = base.state_dict()
    assert any(not torch.equal(start[k], v) for k, v in weights[0].items())
    # not bit for bit: the pieces add the same gradients in another order
    for k, v in weights[0].items():
        torch.testing.assert_close(weights[1][k], v, rtol=0, atol=1e-6)
