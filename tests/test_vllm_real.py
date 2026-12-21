"""The real vLLM engine on a tiny random model. Needs vLLM but no GPU: also runs on the CPU build
(vllm 0.35.0+cpu, Linux). Skipped where vLLM is not installed."""

import asyncio
import importlib.util
import json
import os

import pytest
import yaml

if importlib.util.find_spec("vllm") is None:
    pytest.skip("needs vllm", allow_module_level=True)

os.environ.setdefault("VLLM_CPU_KVCACHE_SPACE", "1")  # GiB; ignored on GPU

from typer.testing import CliRunner

from conftest import make_model
from test_controller import _config, _lines
from turbo_rl.config import load_config
from turbo_rl.tasks.base import Problem

PROBLEMS = [Problem("add", i, "en", 0, f"{i}+1=?") for i in range(4)]


@pytest.fixture(scope="module")
def setup(tmp_path_factory, model_dir, tokenizer):
    from turbo_rl.engine.vllm import VLLMEngine
    from turbo_rl.trainer.ddp import Trainer

    path = _config(tmp_path_factory.mktemp("cfg"), model_dir)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["rollout"].update(backend="vllm", max_new_tokens=200)
    raw["model"]["max_model_len"] = 512
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = load_config(path)
    return cfg, VLLMEngine(cfg, tokenizer), Trainer(cfg, tokenizer)


class _TorchRanks:
    """vLLM's `_ranks_kernel` in PyTorch: Triton's CPU backend does not finish compiling it."""

    def __getitem__(self, grid):
        def run(out, logits, stride, token_ids, *args, **kw):
            out.copy_((logits >= logits.gather(-1, token_ids.long()[:, None])).sum(-1))
        return run


@pytest.fixture(scope="module", autouse=True)
def cpu_kernels():
    """On CPU, skip the sampling-kernel warm-up, which can crash the compiler, and replace the token
    rank kernel, whose output turbo-rl does not use. The engine code is unchanged."""
    import torch
    import vllm

    if torch.cuda.is_available():
        yield
        return
    from vllm.v1.worker.gpu.sample import logprob

    real = vllm.LLM
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vllm, "LLM", lambda *a, **kw: real(
            *a, kernel_config={"enable_jit_warmup": False}, **kw))
        mp.setattr(logprob, "_ranks_kernel", _TorchRanks())
        yield


def _gap(trainer, rollouts):
    from turbo_rl.trainer.ddp import _gaps

    gaps = _gaps(trainer.logps(rollouts), rollouts)
    assert gaps
    return sum(gaps) / len(gaps)


def _generate(engine, **kw):
    async def go():
        return await asyncio.wait_for(asyncio.gather(*[
            engine.generate(p, 4, j, 100 + j, **kw) for j, p in enumerate(PROBLEMS)]), 300)

    return asyncio.run(go())


def test_concurrent_groups_agree_with_trainer(setup):
    _, engine, trainer = setup
    groups = _generate(engine)
    flat = [r for g in groups for r in g]
    for j, g in enumerate(groups):
        assert len(g) == 4
        assert all(r.group_id == j and r.problem is PROBLEMS[j] for r in g)
    assert all(r.token_ids and len(r.token_ids) == len(r.logprobs) for r in flat)
    assert {r.finish_reason for r in flat} <= {"stop", "length"}
    assert len({tuple(r.token_ids) for r in groups[0]}) > 1  # samples differ
    assert _gap(trainer, flat) < 0.02
    assert engine.busy_slots() == 0 and not engine._requests


def test_greedy_and_token_limit(setup):
    _, engine, _ = setup
    g = _generate(engine, greedy=True, max_new_tokens=5)[0]
    assert len({tuple(r.token_ids) for r in g}) == 1 and len(g[0].token_ids) <= 5


def test_cancel_running_group(setup):
    _, engine, _ = setup

    async def go():
        tasks = [asyncio.create_task(engine.generate(p, 4, j, 7 + j))
                 for j, p in enumerate(PROBLEMS[:2])]
        for _ in range(3000):
            await asyncio.sleep(0.005)
            if engine.busy_slots() == 8:
                break
        busy = engine.busy_slots()
        engine.cancel(0)
        return busy, await asyncio.wait_for(asyncio.gather(*tasks), 300)

    busy, (cancelled, kept) = asyncio.run(go())
    assert busy == 8  # both groups were decoding
    partial = [r for r in cancelled if r.finish_reason == "cancelled"]
    assert any(r.token_ids for r in partial)
    assert all(len(r.logprobs) == len(r.token_ids) for r in partial)
    assert all(r.in_loss == bool(r.token_ids) for r in partial)
    assert all(r.finish_reason in ("stop", "length") for r in kept)
    assert engine.busy_slots() == 0 and not engine._requests


def test_weight_sync(setup, tokenizer):
    _, engine, trainer = setup
    new = make_model(tokenizer, seed=1)
    trainer.model.load_state_dict(new.state_dict())
    old = [r for g in _generate(engine) for r in g]  # engine still has the old weights
    stale = _gap(trainer, old)
    engine.load_weights(5, trainer.weights())
    fresh = [r for g in _generate(engine) for r in g]
    assert all(r.version == 5 for r in fresh)
    assert _gap(trainer, fresh) < 0.02 < stale


def test_two_adapters_agree_with_trainer(setup, tokenizer, model_dir):
    """Groups started on one adapter finish on it while newer groups use the next one."""
    from turbo_rl.engine.vllm import VLLMEngine
    from turbo_rl.trainer.ddp import Trainer

    cfg = setup[0].model_copy(deep=True)
    cfg.model.lora.enabled, cfg.model.lora.rank, cfg.model.lora.alpha = True, 8, 16
    cfg.train.learning_rate = 0.05
    engine, trainer = VLLMEngine(cfg, tokenizer), Trainer(cfg, tokenizer)
    base = [r for g in _generate(engine) for r in g]
    assert _gap(trainer, base) < 0.02
    trainer.step(base, [1.0, -1.0, 0.5, -0.5] * len(PROBLEMS))
    engine.load_weights(1, trainer.weights())
    first = [r for g in _generate(engine) for r in g]
    assert {r.version for r in first} == {1} and _gap(trainer, first) < 0.02

    async def go():
        old = asyncio.create_task(engine.generate(PROBLEMS[0], 4, 0, 1))
        for _ in range(3000):
            await asyncio.sleep(0.005)
            if engine.busy_slots() == 4:
                break
        trainer.step(first, [1.0, -1.0, 0.5, -0.5] * len(PROBLEMS))
        engine.load_weights(2, trainer.weights())
        new = asyncio.create_task(engine.generate(PROBLEMS[1], 4, 1, 2))
        return await asyncio.wait_for(asyncio.gather(old, new), 300)

    old, new = asyncio.run(go())
    assert {r.version for r in old} == {1} and {r.version for r in new} == {2}
    assert _gap(trainer, new) < 0.02 < _gap(trainer, old)
    engine.unload_version(1)


def test_train_end_to_end(tmp_path, model_dir):
    from turbo_rl.cli import app

    path = _config(tmp_path, model_dir, agreement_max_gap=0.02)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["rollout"]["backend"] = "vllm"
    raw["model"]["max_model_len"] = 512
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    res = CliRunner().invoke(app, ["train", str(path)])
    assert res.exit_code == 0, (res.output, res.exception)
    run = tmp_path / "runs" / "smoke"
    steps = _lines(run / "steps.jsonl")
    assert len(steps) == 3 and all(s["agreement_gap"] < 0.02 for s in steps)
    assert json.loads((run / "summary.json").read_text())["agreement_check_gap"] < 0.02
