"""GPU tests on one GPU with the vLLM backend: five steps of the pilot model, the cost of
serving two LoRA adapters together, and QLoRA's engine-trainer gap.

`turbo-rl train` stops with an error when the start-up agreement check fails
(docs/how-it-works/loss.md), so a zero exit code means it passed; its gap (`agreement_check_gap` in
summary.json) and the per-step `agreement_gap` in steps.jsonl are checked against the limit.
The end-of-run eval is cut to one seed per task in English.
Runs on Modal with `modal run scripts/modal_run.py --arm gpu-test`; skipped without CUDA and vLLM.
"""

import importlib.util
import itertools
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
if not torch.cuda.is_available() or importlib.util.find_spec("vllm") is None:
    pytest.skip("needs a CUDA GPU and vllm", allow_module_level=True)

ROOT = Path(__file__).resolve().parents[1]
DRAIN_SLOWDOWN = 0.15  # above this, finishing the old answers before the new adapter pays


def _train(path):
    """`turbo-rl train` in its own process: a second vLLM start in one
    process can fail ("world group is not initialized")."""
    run = subprocess.run([sys.executable, "-m", "turbo_rl.cli", "train", str(path)],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert run.returncode == 0, run.stdout[-3000:]


@pytest.mark.parametrize("variant", ["sync", "carryover_drain_full", "speculative_ngram"])
def test_five_steps_vllm_agreement(tmp_path, variant, capsys):
    """`sync`: the pilot as is. `carryover_drain_full`: carry-over with full fine-tuning, which
    `train.carryover_drain` allows (the old answers finish before the weights change).
    `speculative_ngram`: the pilot with n-gram speculative decoding; its log-probabilities must
    still agree with the trainer's. Each variant prints its tokens per second, to compare."""
    cfg = yaml.safe_load((ROOT / "configs" / "pilot_sync.yaml").read_text(encoding="utf-8"))
    if variant == "carryover_drain_full":
        cfg["mode"] = "carryover"
        cfg.setdefault("train", {})["carryover_drain"] = True
        cfg.setdefault("model", {}).setdefault("lora", {})["enabled"] = False
    if variant == "speculative_ngram":
        cfg.setdefault("rollout", {})["speculative_ngram_tokens"] = 4
    cfg.setdefault("run", {}).update(name="gpu-test", steps=5, output_dir=str(tmp_path))
    cfg.setdefault("rollout", {})["backend"] = "vllm"
    if os.environ.get("TURBO_RL_TEST_MODEL"):  # pinned local snapshot (set by modal_run.py)
        cfg.setdefault("model", {}).update(name=os.environ["TURBO_RL_TEST_MODEL"], revision=None)
    cfg["eval"] = {"every_steps": 1000, "seeds_per_task": 1, "benchmarks": [],
                   "max_new_tokens": 1024, "languages": ["en"]}
    path = tmp_path / "gpu_test.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    _train(path)

    lines = (tmp_path / "gpu-test" / "steps.jsonl").read_text(encoding="utf-8").splitlines()
    steps = [json.loads(line) for line in lines if line.strip()]
    assert len(steps) == 5
    max_gap = cfg["check"]["agreement_max_gap"]
    gaps = [s["agreement_gap"] for s in steps]
    if variant == "carryover_drain_full":
        # drain trains every later batch one version late: no fresh answer to compare
        assert gaps[1:] == [None] * 4, gaps
        gaps = gaps[:1]
    assert all(isinstance(g, float) and g <= max_gap for g in gaps), gaps
    summary = json.loads((tmp_path / "gpu-test" / "summary.json").read_text(encoding="utf-8"))
    assert isinstance(summary["agreement_check_gap"], float)
    assert summary["agreement_check_gap"] <= max_gap
    with capsys.disabled():
        print(f"\n{variant}:", json.dumps({k: summary.get(k) for k in (
            "agreement_check_gap", "tokens_per_s", "tokens_per_s_per_gpu",
            "model_tflops_per_s_per_gpu", "mfu")}))


@pytest.mark.parametrize("engine_quantized", [True, False])
def test_qlora_agreement(tmp_path, engine_quantized, capsys):
    """QLoRA: the trainer's base in NF4 under the LoRA adapter, three steps. With the engine on
    the same 4-bit base the gap must stay under the pilot's limit. With the engine on the
    unquantized base the limit is lifted and the gap is only printed: it adds the
    quantization error."""
    pytest.importorskip("bitsandbytes")
    if engine_quantized:
        pytest.importorskip("vllm_bnb_plugin")
    cfg = yaml.safe_load((ROOT / "configs" / "pilot_sync.yaml").read_text(encoding="utf-8"))
    max_gap = cfg["check"]["agreement_max_gap"]
    model = cfg.setdefault("model", {})
    model.update(quantize="nf4", engine_quantized=engine_quantized)
    model.setdefault("lora", {}).update(enabled=True, rank=32, alpha=64)
    if not engine_quantized:
        cfg["check"]["agreement_max_gap"] = 10.0
    cfg.setdefault("run", {}).update(name="gpu-test", steps=3, output_dir=str(tmp_path))
    cfg.setdefault("rollout", {})["backend"] = "vllm"
    if os.environ.get("TURBO_RL_TEST_MODEL"):
        model.update(name=os.environ["TURBO_RL_TEST_MODEL"], revision=None)
    cfg["eval"] = {"every_steps": 1000, "seeds_per_task": 1, "benchmarks": [],
                   "max_new_tokens": 1024, "languages": ["en"]}
    path = tmp_path / "gpu_test.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    _train(path)
    summary = json.loads((tmp_path / "gpu-test" / "summary.json").read_text(encoding="utf-8"))
    lines = (tmp_path / "gpu-test" / "steps.jsonl").read_text(encoding="utf-8").splitlines()
    gaps = [json.loads(line)["agreement_gap"] for line in lines if line.strip()]
    if engine_quantized:
        assert summary["agreement_check_gap"] <= max_gap
        assert all(isinstance(g, float) and g <= max_gap for g in gaps), gaps
    with capsys.disabled():
        print(f"\nqlora engine_quantized={engine_quantized}:", json.dumps({
            "agreement_check_gap": summary["agreement_check_gap"], "step_gaps": gaps,
            "limit": max_gap, "tokens_per_s": summary.get("tokens_per_s")}))


def test_two_adapter_throughput(tmp_path, capsys):
    """Tokens per second with every request on one adapter, and with half on each of two.
    Reports the slowdown, and recommends `train.carryover_drain` when it is over 15%."""
    import asyncio
    import time

    from transformers import AutoTokenizer

    from turbo_rl.config import load_config
    from turbo_rl.engine.vllm import VLLMEngine
    from turbo_rl.tasks.base import Problem
    from turbo_rl.trainer.ddp import Trainer

    cfg = load_config(ROOT / "configs" / "pilot_carryover.yaml")
    if os.environ.get("TURBO_RL_TEST_MODEL"):
        cfg.model.name, cfg.model.revision = os.environ["TURBO_RL_TEST_MODEL"], None
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name, revision=cfg.model.revision)
    engine = VLLMEngine(cfg, tokenizer)
    trainer = Trainer(cfg, tokenizer)
    # Two different adapters of the real shape; B starts at zero, so give it small values.
    for version in (1, 2):
        torch.manual_seed(version)
        engine.load_weights(version, [(n, torch.randn_like(t) * 1e-4 if "lora_B" in n else t)
                                      for n, t in trainer.weights()])
    del trainer
    torch.cuda.empty_cache()

    groups, size = cfg.rollout.prompts_per_step, cfg.rollout.group_size
    ids = itertools.count()

    async def run(versions):
        tasks = []
        for i in range(groups):
            engine._version = versions[i % len(versions)]  # the adapter new requests use
            problem = Problem("add", i, "en", 0, f"Count upwards from {i} in words.")
            gid = next(ids)
            tasks.append(asyncio.create_task(engine.generate(problem, size, gid, seed=gid)))
            await asyncio.sleep(0)
        start = time.perf_counter()
        out = await asyncio.gather(*tasks)
        tokens = sum(len(r.token_ids) for g in out for r in g)
        assert {g[0].version for g in out} == set(versions)
        return tokens / (time.perf_counter() - start)

    asyncio.run(run([1, 2]))  # warm-up
    one, two = [], []
    for _ in range(5):  # interleaved, so that drift hits both alike
        one.append(asyncio.run(run([2])))
        two.append(asyncio.run(run([1, 2])))
    a, b = statistics.median(one), statistics.median(two)
    result = {"one_adapter_tok_s": one, "two_adapters_tok_s": two, "slowdown": 1 - b / a,
              "recommend_carryover_drain": 1 - b / a > DRAIN_SLOWDOWN}
    with capsys.disabled():
        print("\ntwo-adapter throughput:", json.dumps(result))
