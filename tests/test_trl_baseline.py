"""The TRL baselines of scripts/train_trl.py and their side in compare_efficiency.py, on CPU.
Nothing here starts TRL training or a vLLM server."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import pickle
import sys
from pathlib import Path

import pytest
import torch

from turbo_rl.config import load_config

ROOT = Path(__file__).resolve().parents[1]
BIG = ROOT / "configs" / "big_carryover.yaml"


def _script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # pickle finds PilotReward through it
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def trl_script():
    return _script("train_trl")


def _fields(cls) -> set[str]:
    return {f.name for f in dataclasses.fields(cls)}


@pytest.mark.parametrize("baseline", ["colocate", "sleep", "dapo"])
def test_grpo_kwargs(trl_script, tmp_path, baseline):
    from trl import GRPOConfig

    cfg = load_config(BIG)
    kw = trl_script.grpo_kwargs(cfg, tmp_path, baseline=baseline)
    assert set(kw) <= _fields(GRPOConfig)
    assert kw["vllm_enable_sleep_mode"] is (baseline == "sleep")
    assert kw["loss_type"] == "dapo" and kw["vllm_mode"] == "colocate"
    assert kw["per_device_train_batch_size"] * kw["gradient_accumulation_steps"] == 64
    assert kw["mask_truncated_completions"] is True
    with pytest.raises(ValueError):
        trl_script.grpo_kwargs(cfg, tmp_path, baseline="async")


def test_async_kwargs(trl_script, tmp_path):
    from trl import AsyncGRPOConfig

    cfg = load_config(BIG)
    kw = trl_script.async_kwargs(cfg, tmp_path, "http://h:1")
    assert set(kw) <= _fields(AsyncGRPOConfig)
    assert kw["max_staleness"] == cfg.train.max_version_lag
    assert kw["token_budget"] == cfg.train.micro_batch * cfg.model.max_model_len
    assert kw["gradient_accumulation_steps"] == 64 // cfg.train.micro_batch
    assert kw["score_centering"] is False and kw["remove_unused_columns"] is False
    assert kw["chat_template_kwargs"] == {"enable_thinking": True}


def test_serve_command(trl_script):
    cfg = load_config(BIG)
    cmd, env = trl_script.serve_command(cfg, "/snap", port=8123)
    assert cmd[cmd.index("serve") + 1] == "/snap"
    assert cmd[cmd.index("--max-model-len") + 1] == str(cfg.model.max_model_len)
    assert cmd[cmd.index("--max-lora-rank") + 1] == "32"
    assert cmd[cmd.index("--max-loras") + 1] == str(cfg.train.max_version_lag + 2)
    assert cmd[cmd.index("--port") + 1] == "8123"
    assert env == {"VLLM_SERVER_DEV_MODE": "1", "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1"}
    no_lora = cfg.model_copy(update={"model": cfg.model.model_copy(
        update={"lora": cfg.model.lora.model_copy(update={"enabled": False})})})
    cmd, env = trl_script.serve_command(no_lora, "/snap")
    assert "--enable-lora" not in cmd and env == {"VLLM_SERVER_DEV_MODE": "1"}


def _batch():
    mask = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 0, 0], [1, 0, 0, 0, 0], [1, 1, 1, 1, 0]])
    return {"prompt_ids": torch.arange(12).view(4, 3), "prompt_mask": torch.ones(4, 3),
            "completion_ids": torch.arange(20).view(4, 5), "completion_mask": mask,
            "old_per_token_logps": torch.randn(4, 5),
            "advantages": torch.tensor([0.0, 1.5, 0.0, -0.5]),
            "num_items_in_batch": torch.tensor(10.0)}


def test_drop_zero_advantage(trl_script):
    b = _batch()
    out = trl_script.drop_zero_advantage(b)
    assert out["advantages"].tolist() == [1.5, -0.5]
    assert out["prompt_ids"].tolist() == b["prompt_ids"][[1, 3]].tolist()
    assert out["completion_mask"].shape == (2, 4)  # trailing column with no loss token cut
    assert torch.equal(out["old_per_token_logps"], b["old_per_token_logps"][[1, 3], :4])
    assert out["num_items_in_batch"] is b["num_items_in_batch"]  # the normalizer is untouched


def test_drop_zero_advantage_keeps_one_row(trl_script):
    b = _batch()
    b["advantages"] = torch.zeros(4)
    out = trl_script.drop_zero_advantage(b)
    assert out["advantages"].tolist() == [0.0] and out["completion_ids"].shape == (1, 2)
    b = _batch()
    b["advantages"] = torch.ones(4)
    out = trl_script.drop_zero_advantage(b)
    assert out["completion_ids"].shape == (4, 4) and out["prompt_ids"].shape == (4, 3)


def test_skipped_rows_leave_the_loss_unchanged(trl_script):
    """TRL's dapo loss: sum over loss tokens of -A * ratio, over a fixed normalizer. Rows with
    A = 0 add nothing, so dropping them and the empty columns gives the same value."""

    def loss(inp):
        logp = inp["old_per_token_logps"]
        per_token = -inp["advantages"].unsqueeze(1) * torch.exp(logp - logp.detach())
        return (per_token * inp["completion_mask"]).sum() / inp["num_items_in_batch"]

    b = _batch()
    assert torch.allclose(loss(b), loss(trl_script.drop_zero_advantage(b)))


def test_pilot_reward_pickles_and_loads_lazily(trl_script, tmp_path, monkeypatch):
    pilot = tmp_path / "taskgen" / trl_script.PILOT
    pilot.mkdir(parents=True)
    (pilot / "train_grpo.py").write_text(
        "def make_reward_func(log_path, fmt, max_len, min_chars):\n"
        "    def f(prompts, completions, **kw):\n"
        "        return [len(c) + fmt for c in completions]\n"
        "    return f\n", encoding="utf-8")
    monkeypatch.delitem(sys.modules, "train_grpo", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    r = trl_script.PilotReward(tmp_path / "taskgen", tmp_path / "r.jsonl", 0.5, 10, 0)
    r = pickle.loads(pickle.dumps(r))
    assert r(prompts=["p", "p"], completions=["ab", "c"], info_json=["{}", "{}"]) == [2.5, 1.5]
    pickle.dumps(r)  # still picklable after the first call (no lock or closure in the state)


def _trl_run(tmp_path: Path, baseline: str | None, per_step: list[float] | None):
    run = tmp_path / "run"
    (run / "train").mkdir(parents=True)
    (run / "train" / "step_times.jsonl").write_text(
        "".join(json.dumps({"step": i + 1, "step_time_s": 10.0}) + "\n" for i in range(2)))
    hist = [{"completions/mean_length": 100.0, "step": i + 1} for i in range(2)]
    for h, n in zip(hist, per_step or []):
        h["batch/samples_per_step"] = n
    (run / "train" / "log_history.json").write_text(json.dumps(hist))
    if baseline:
        (run / "train" / "baseline.json").write_text(json.dumps({"baseline": baseline}))
    (run / "gpu.jsonl").write_text(json.dumps({"t": 1.0, "gpu": 0, "util_pct": 90.0,
                                               "mem_used_mb": 1}) + "\n")
    return run


def test_compare_efficiency_trl_sides(tmp_path):
    ce = _script("compare_efficiency")
    old = ce.summarise(_trl_run(tmp_path / "a", None, None), 1.0, BIG)
    assert old["side"] == "trl" and old["answers_per_step"] == 64
    assert old["answer_tokens_per_gpu_s"] == 640.0  # 100 tokens x 64 answers / 10 s
    asyn = ce.summarise(_trl_run(tmp_path / "b", "async", [80.0, 96.0]), 1.0, BIG)
    assert asyn["side"] == "trl-async" and asyn["answers_per_step"] == 88.0
    assert asyn["answer_tokens_per_gpu_s"] == 880.0
