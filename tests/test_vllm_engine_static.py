"""CPU tests of the vLLM engine's pure helpers; vLLM itself is not imported."""

import json
import os
from types import SimpleNamespace

import pytest
import torch

from turbo_rl.config import Config
from turbo_rl.engine.vllm import (
    lora_kwargs,
    max_slots_for,
    sample_seed,
    to_rollout,
    write_adapter,
)
from turbo_rl.tasks.base import Problem

PROBLEM = Problem(task="t", seed=1, language="en", difficulty=1, prompt="p")


def _completion(token_ids, logprobs, reason="stop"):
    lp = [{t: SimpleNamespace(logprob=v), t + 1: SimpleNamespace(logprob=-99.0)}
          for t, v in zip(token_ids, logprobs)]
    return SimpleNamespace(token_ids=token_ids, logprobs=lp, text="x", finish_reason=reason)


def test_sample_seed_deterministic_and_distinct():
    seeds = [sample_seed(7, i) for i in range(64)]
    assert seeds == [sample_seed(7, i) for i in range(64)]
    assert len(set(seeds)) == 64
    assert sample_seed(7, 0) != sample_seed(8, 0)
    assert all(0 <= s < 2**63 for s in seeds)


def test_to_rollout_reads_sampled_token_logprob():
    r = to_rollout(PROBLEM, 3, 5, _completion([10, 20], [-0.5, -1.5], "length"))
    assert r.token_ids == [10, 20]
    assert r.logprobs == [-0.5, -1.5]
    assert (r.group_id, r.version, r.finish_reason, r.text) == (3, 5, "length", "x")


def test_to_rollout_maps_abort_and_rejects_unknown():
    assert to_rollout(PROBLEM, 0, 0, _completion([], [], "abort")).finish_reason == "cancelled"
    with pytest.raises(RuntimeError):
        to_rollout(PROBLEM, 0, 0, _completion([1], [-1.0], "error"))


def test_max_slots_uses_resolved_over_request():
    cfg = Config.model_validate({"rollout": {"prompts_per_step": 8, "group_size": 8}})
    assert max_slots_for(cfg.rollout) == 10 * 8  # ceil(8 * 1.25) prompts in strict mode


class _FakeEngine:
    """Stand-in for vLLM 0.35's LLMEngine: each request finishes after one step with 2 tokens.

    Like vLLM, `enqueue` returns internal ids "<external>-<8 chars>", outputs carry the external
    id, and `abort_request` (internal=False) only knows external ids.
    """

    def __init__(self):
        self.live, self.aborted, self.params = {}, [], []  # live: external id -> seed
        self.loras, self.used, self.calls = {}, [], []  # id -> path; adapter name per request
        self.output_processor = SimpleNamespace(request_states={})  # by internal id
        sched = SimpleNamespace(running=[], requests={})
        self.engine_core = SimpleNamespace(engine_core=SimpleNamespace(scheduler=sched))

    def add_lora(self, request):
        assert request.lora_int_id >= 1 and request.lora_int_id not in self.loras
        assert set(os.listdir(request.lora_path)) == {"adapter_model.safetensors",
                                                      "adapter_config.json"}
        self.loras[request.lora_int_id] = request.lora_path
        self.calls.append(("add", request.lora_name))
        return True

    def remove_lora(self, lora_id):
        assert os.path.isdir(self.loras.pop(lora_id))
        self.calls.append(("remove", lora_id))
        return True

    def has_unfinished_requests(self):
        return bool(self.live)

    def abort_request(self, ids, internal=False):
        assert not internal and all(rid in self.live for rid in ids), ids
        self.aborted += ids
        self.calls.append(("abort", len(ids)))
        for rid in ids:
            self.live.pop(rid)

    def step(self):
        done = [SimpleNamespace(request_id=rid, finished=True,
                                outputs=[_completion([seed % 7, 1], [-0.1, -0.2])])
                for rid, seed in self.live.items()]
        self.live = {}
        return done


class _FakeState:
    """Output collected so far, as vLLM's RequestState with FINAL_ONLY."""

    def __init__(self, token_ids=()):
        self.token_ids = list(token_ids)

    def make_request_output(self, new_token_ids, pooling_output, finish_reason, stop_reason):
        assert (new_token_ids, pooling_output, finish_reason) == ([], None, "ABORT")
        lps = [-float(t) for t in self.token_ids]
        return SimpleNamespace(outputs=[_completion(self.token_ids, lps, "abort")])


class _FakeLLM:
    def __init__(self):
        self.llm_engine, self.n = _FakeEngine(), 0

    def enqueue(self, prompts, params, use_tqdm=False, lora_request=None):
        ids = []
        self.llm_engine.used += [getattr(lora_request, "lora_name", None)] * len(params)
        for p in params:
            ids.append(f"{self.n}-a1b2c3d4")
            self.llm_engine.output_processor.request_states[ids[-1]] = _FakeState()
            self.llm_engine.live[str(self.n)] = p.seed
            self.llm_engine.params.append(p)
            self.n += 1
        return ids

    def reset_prefix_cache(self):
        return True


def _fake_engine(monkeypatch, lora=False):
    import itertools
    import sys

    from turbo_rl.engine import vllm as mod

    fake = SimpleNamespace(SamplingParams=lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setitem(sys.modules, "vllm", fake)
    monkeypatch.setitem(sys.modules, "vllm.inputs", SimpleNamespace(TokensPrompt=dict))
    request = lambda name, i, path: SimpleNamespace(  # noqa: E731
        lora_name=name, lora_int_id=i, lora_path=path)
    monkeypatch.setitem(sys.modules, "vllm.v1", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm.v1.engine",
                        SimpleNamespace(FinishReason=SimpleNamespace(ABORT="ABORT")))
    monkeypatch.setitem(sys.modules, "vllm.lora", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm.lora.request", SimpleNamespace(LoRARequest=request))
    monkeypatch.setattr("turbo_rl.engine.prompting.encode_prompt", lambda tok, p, think: [1, 2, 3])
    eng = object.__new__(mod.VLLMEngine)
    import threading
    from collections import deque

    eng.cfg = Config.model_validate({"rollout": {"backend": "vllm"},
                                     "model": {"lora": {"enabled": lora, "rank": 4}}})
    eng.tokenizer, eng._llm, eng._version = None, _FakeLLM(), 3
    eng._step_lock, eng._adds, eng._aborts = threading.Lock(), deque(), deque()
    eng._groups, eng._requests, eng._reset_pending, eng._loop_task = {}, {}, False, None
    eng._failure = None
    eng._adapters, eng._lora_ids = {0: (None, None)}, itertools.count(1)
    return eng


def test_generate_and_cancel_with_fake_llm(monkeypatch):
    import asyncio

    eng = _fake_engine(monkeypatch)

    async def go():
        # timeout: a request-id mismatch makes the group wait forever
        a = await asyncio.wait_for(eng.generate(PROBLEM, 4, group_id=1, seed=11), 10)
        task = asyncio.ensure_future(eng.generate(PROBLEM, 2, group_id=2, seed=12))
        await asyncio.sleep(0)
        eng.cancel(2)
        return a, await task

    a, b = asyncio.run(go())
    assert [r.token_ids[0] for r in a] == [sample_seed(11, i) % 7 for i in range(4)]
    assert all(r.version == 3 and r.finish_reason == "stop" for r in a)
    assert [(r.finish_reason, r.token_ids, r.in_loss) for r in b] == [("cancelled", [], False)] * 2
    assert eng.busy_slots() == 0


def test_greedy_and_max_new_tokens_reach_sampling_params(monkeypatch):
    import asyncio

    eng = _fake_engine(monkeypatch)
    asyncio.run(eng.generate(PROBLEM, 1, group_id=1, seed=0, greedy=True, max_new_tokens=7))
    asyncio.run(eng.generate(PROBLEM, 1, group_id=2, seed=0))
    greedy, sampled = eng._llm.llm_engine.params
    r = eng.cfg.rollout
    assert (greedy.temperature, greedy.max_tokens) == (0.0, 7)
    assert (sampled.temperature, sampled.max_tokens) == (r.temperature, r.max_new_tokens)


def test_busy_slots_reads_scheduler(monkeypatch):
    eng = _fake_engine(monkeypatch)
    eng._llm.llm_engine.engine_core.engine_core.scheduler.running = [object()] * 3
    assert eng.busy_slots() == 3


def test_cancel_returns_partial_output_and_aborts_by_external_id(monkeypatch):
    import asyncio

    eng = _fake_engine(monkeypatch)
    llm = eng._llm.llm_engine
    states = llm.output_processor.request_states

    def step():  # request 0 finishes; 1 has two tokens; 2 has none
        states["1-a1b2c3d4"].token_ids = [5, 6]
        return [SimpleNamespace(request_id="0", finished=True,
                                outputs=[_completion([7, 1], [-0.1, -0.2])])]

    async def go():
        eng._ensure_loop = lambda: None  # ticks are made by hand
        task = asyncio.ensure_future(eng.generate(PROBLEM, 3, group_id=5, seed=0))
        await asyncio.sleep(0)
        llm.step = step
        assert eng._tick() == [] and set(eng._requests) == {"1", "2"}
        eng.cancel(5)
        assert eng.progress(5) is None
        llm.step = lambda: []
        eng._tick()
        return await asyncio.wait_for(task, 10)

    out = asyncio.run(go())
    assert [(r.finish_reason, r.token_ids, r.logprobs, r.in_loss, r.version) for r in out] == [
        ("stop", [7, 1], [-0.1, -0.2], True, 3), ("cancelled", [5, 6], [-5.0, -6.0], True, 3),
        ("cancelled", [], [], False, 3)]
    assert sorted(llm.aborted) == ["1", "2"] and not eng._requests and not eng._aborts


def test_cancel_during_the_last_step_keeps_the_finished_answers(monkeypatch):
    import asyncio

    eng = _fake_engine(monkeypatch)
    llm = eng._llm.llm_engine

    def step():  # the cancel arrives while the step that finishes the group is running
        eng.cancel(1)
        return type(llm).step(llm)

    llm.step = step
    out = asyncio.run(asyncio.wait_for(eng.generate(PROBLEM, 2, group_id=1, seed=0), 10))
    assert [r.finish_reason for r in out] == ["stop"] * 2 and not llm.aborted


def test_engine_failure_reaches_cancelled_groups(monkeypatch):
    import asyncio

    eng = _fake_engine(monkeypatch)

    def step():
        eng.cancel(1)
        raise RuntimeError("engine died")

    eng._llm.llm_engine.step = step
    with pytest.raises(RuntimeError, match="engine died"):
        asyncio.run(asyncio.wait_for(eng.generate(PROBLEM, 2, group_id=1, seed=0), 10))
    with pytest.raises(RuntimeError, match="failed earlier"):  # later calls fail at once
        asyncio.run(asyncio.wait_for(eng.generate(PROBLEM, 2, group_id=2, seed=0), 10))


ADAPTER = {f"base_model.model.model.layers.0.{m}.lora_{ab}.weight": torch.ones(shape)
           for m in ("self_attn.q_proj", "mlp.up_proj")
           for ab, shape in (("A", (4, 8)), ("B", (8, 4)))}


def test_progress_reads_the_scheduler(monkeypatch):
    import asyncio

    eng = _fake_engine(monkeypatch)
    llm = eng._llm.llm_engine
    sched = llm.engine_core.engine_core.scheduler

    async def go():
        assert eng.progress(1) is None
        task = asyncio.ensure_future(eng.generate(PROBLEM, 2, group_id=1, seed=0))
        await asyncio.sleep(0)
        assert eng.progress(1) == [(0, False)] * 2
        seen = []

        def step():  # first request finished before, second still running
            group = eng._groups[1]
            sched.requests = {group.ids[1]: SimpleNamespace(num_output_tokens=130)}
            group.results[0] = to_rollout(PROBLEM, 1, 0, _completion([5, 6, 7], [-1.0] * 3))
            seen.append(eng.progress(1))
            return type(llm).step(llm)

        llm.step = step
        await asyncio.wait_for(task, 10)
        return seen

    assert asyncio.run(go()) == [[(3, True), (130, False)]]
    assert eng.progress(1) is None


def test_lora_kwargs_and_adapter_files(tmp_path):
    from safetensors.torch import load_file

    cfg = Config.model_validate({"mode": "carryover",
                                 "model": {"lora": {"enabled": True, "rank": 20, "alpha": 40}}})
    assert lora_kwargs(cfg) == {"enable_lora": True, "max_loras": 2, "max_cpu_loras": 2,
                                "max_lora_rank": 32}  # vLLM takes fixed ranks only
    write_adapter(str(tmp_path), cfg.model.lora, ADAPTER)
    meta = json.loads((tmp_path / "adapter_config.json").read_text())
    assert (meta["r"], meta["lora_alpha"], meta["bias"]) == (20, 40, "none")
    assert meta["target_modules"] == ["q_proj", "up_proj"]
    assert set(load_file(tmp_path / "adapter_model.safetensors")) == set(ADAPTER)


def test_lora_requests_keep_the_version_of_their_submission(monkeypatch):
    import asyncio

    eng = _fake_engine(monkeypatch, lora=True)
    eng._version = 0
    llm = eng._llm.llm_engine

    async def go():
        base = await eng.generate(PROBLEM, 1, group_id=1, seed=0)
        eng.load_weights(1, ADAPTER.items())
        old = asyncio.ensure_future(eng.generate(PROBLEM, 1, group_id=2, seed=0))
        await asyncio.sleep(0)  # submitted, not yet handed to vLLM
        eng.load_weights(2, ADAPTER.items())
        new = await eng.generate(PROBLEM, 1, group_id=3, seed=0)
        return base, await old, new

    base, old, new = asyncio.run(go())
    assert [g[0].version for g in (base, old, new)] == [0, 1, 2]
    assert llm.used == [None, "v1", "v2"]
    paths = dict(llm.loras)
    assert len(set(paths.values())) == 2  # the prefix cache is keyed by name and path
    eng.unload_version(0)
    eng.unload_version(1)
    assert list(llm.loras) == [2] and not os.path.exists(paths[1]) and os.path.isdir(paths[2])
    eng.load_weights(2, ADAPTER.items())  # same version again: replaced under a new id
    assert list(llm.loras) == [3] and not os.path.exists(paths[2])
    eng.unload_version(2)


def test_unload_aborts_cancelled_requests_first(monkeypatch):
    import asyncio

    eng = _fake_engine(monkeypatch, lora=True)
    llm = eng._llm.llm_engine
    eng.load_weights(1, ADAPTER.items())

    async def go():
        eng._ensure_loop = lambda: None  # no step loop: requests stay in the engine
        task = asyncio.ensure_future(eng.generate(PROBLEM, 2, group_id=1, seed=0))
        await asyncio.sleep(0)
        llm.step = lambda: []
        eng._tick()
        eng.cancel(1)
        eng.unload_version(1)
        await asyncio.wait_for(task, 10)

    asyncio.run(go())
    assert llm.calls == [("add", "v1"), ("abort", 2), ("remove", 1)] and not eng._requests


def test_speculative_kwargs_map_to_vllm_ngram():
    from turbo_rl.engine.vllm import speculative_kwargs

    cfg = Config.model_validate({})
    assert speculative_kwargs(cfg.rollout) == {}
    cfg = Config.model_validate({"rollout": {"speculative_ngram_tokens": 4}})
    assert speculative_kwargs(cfg.rollout) == {
        "speculative_config": {"method": "ngram", "num_speculative_tokens": 4}}


def test_speculative_needs_vllm_backend():
    from turbo_rl.controller import check_implemented

    cfg = Config.model_validate({"rollout": {"backend": "hf", "speculative_ngram_tokens": 4}})
    with pytest.raises(ValueError, match="needs rollout.backend vllm"):
        check_implemented(cfg)


def test_compat_probe_accepts_the_pinned_layout():
    from turbo_rl.engine import vllm_compat as compat

    llm = _FakeLLM()
    compat.probe(llm, full_weights=False)
    assert compat.get(llm, "scheduler") is llm.llm_engine.engine_core.engine_core.scheduler
    assert compat.external_id("12-a1b2c3d4") == "12"
    assert compat.external_id("a-b-a1b2c3d4") == "a-b"


def test_compat_probe_names_a_moved_path():
    from turbo_rl.engine import vllm_compat as compat

    llm = _FakeLLM()
    with pytest.raises(compat.VLLMCompatError, match="model_executor"):
        compat.probe(llm, full_weights=True)  # the fake has no model executor
    del llm.llm_engine.engine_core.engine_core.scheduler.requests
    with pytest.raises(compat.VLLMCompatError, match="requests"):
        compat.probe(llm, full_weights=False)
    llm.llm_engine.engine_core = SimpleNamespace()
    with pytest.raises(compat.VLLMCompatError, match="engine_core.engine_core.scheduler"):
        compat.get(llm, "scheduler")


def test_compat_version_check(monkeypatch):
    from turbo_rl.engine import vllm_compat as compat

    compat.check_version(compat.PINNED)
    monkeypatch.delenv(compat.ANY_VERSION_ENV, raising=False)
    with pytest.raises(compat.VLLMCompatError, match="tested on"):
        compat.check_version("0.36.0")
    monkeypatch.setenv(compat.ANY_VERSION_ENV, "1")
    with pytest.warns(UserWarning, match="not the tested"):
        compat.check_version("0.36.0")
