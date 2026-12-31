"""Training runs end to end on CPU: tiny model, JSONL tasks, hf backend."""

import importlib.machinery
import json
import sys
import types
from pathlib import Path

import pytest
import torch
import yaml
from safetensors.torch import load_file
from typer.testing import CliRunner

from conftest import write_jsonl
from turbo_rl.cli import app
from turbo_rl.config import Config, load_config
from turbo_rl.controller import _step_record, check_implemented, make_source, request_seed
from turbo_rl.tasks.base import eval_seeds

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def _config(tmp_path, model_dir, **check):
    data = write_jsonl(tmp_path / "tasks.jsonl", ["add", "sub", "mul"], ["en", "it"],
                       list(range(8)) + eval_seeds(2))
    cfg = {
        "run": {"name": "smoke", "seed": 3, "steps": 3, "output_dir": str(tmp_path / "runs")},
        "model": {"name": str(model_dir), "dtype": "bf16"},
        "rollout": {"backend": "hf", "group_size": 4, "prompts_per_step": 2,
                    "max_new_tokens": 12, "over_request": 1.0, "long_queue": False},
        "train": {"learning_rate": 1e-3, "warmup_steps": 1, "micro_batch": 4,
                  "tail_fill": False},
        "tasks": {"source": "jsonl", "path": str(data), "languages": ["all"],
                  "held_out_tasks": ["mul"], "items_per_task": 4, "problem_seed": 0},
        "rewards": {"min_working_chars": 0},
        "eval": {"every_steps": 2, "seeds_per_task": 2, "max_new_tokens": 6},
        "check": {"agreement_samples": 8, "agreement_max_gap": 10.0, **check},
    }
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def _edit(path, name, **sections):
    """A copy of a config under another run name, with some keys changed."""
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["run"]["name"] = name
    for section, values in sections.items():
        if isinstance(values, dict):
            cfg.setdefault(section, {}).update(values)
        else:
            cfg[section] = values
    out = path.with_name(f"{name}.yaml")
    out.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return out


def _weights(run):
    return load_file(run / "final" / "model.safetensors")


def _lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def test_example_configs(monkeypatch):
    monkeypatch.chdir(ROOT)  # their tasks.source is a path from the repository
    for name in ("sync", "strict", "carryover"):
        cfg = load_config(ROOT / "configs" / f"{name}.yaml")
        check_implemented(cfg)
        source = make_source(cfg)
        assert set(cfg.tasks.held_out_tasks) < set(source.tasks())


def test_bad_settings_fail_at_start(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)  # as if it were not installed
    path = tmp_path / "x.yaml"
    path.write_text(yaml.safe_dump({"run": {"output_dir": str(tmp_path)},
                                    "logging": {"wandb": True}}), encoding="utf-8")
    res = runner.invoke(app, ["train", str(path)])
    assert isinstance(res.exception, ModuleNotFoundError) and "pip install" in str(res.exception)
    assert not (tmp_path / "example").exists()
    with pytest.raises(ValueError, match="carryover needs model.lora"):
        check_implemented(Config(mode="carryover"))
    res = runner.invoke(app, ["train", str(ROOT / "configs" / "sync.yaml"),
                              "--resume", str(tmp_path)])
    assert isinstance(res.exception, FileNotFoundError)


def test_request_seed():
    assert request_seed(1, 2, 3) == request_seed(1, 2, 3) != request_seed(1, 2, 4)
    assert 0 <= request_seed(1, 2, 3) < 2**63


def test_entropy_is_minus_the_mean_logprob_of_all_sampled_tokens():
    def group(*logprobs):
        problem = types.SimpleNamespace(task="add", seed=0, language="en")
        return [types.SimpleNamespace(problem=problem, reward=0.0, finish_reason="stop",
                                      token_ids=[0] * len(lp), logprobs=lp, version=0,
                                      in_loss=True) for lp in logprobs]

    result = types.SimpleNamespace(groups=[group([-1.0, -2.0, -3.0], [-0.5])],
                                   zero_groups=[group([-3.5])],  # dropped by refill: counts too
                                   train_out={"agreement_gap": None}, version=0,
                                   stats=lambda: {})
    assert _step_record(Config(), 1, result, 0)["entropy_mean"] == pytest.approx(2.0)


def test_train_eval_report(tmp_path, model_dir):
    path = _config(tmp_path, model_dir)
    res = runner.invoke(app, ["train", str(path)])
    assert res.exit_code == 0, res.output
    run = tmp_path / "runs" / "smoke"
    for name in ("steps.jsonl", "gpu.jsonl", "eval.jsonl", "summary.json", "config.yaml"):
        assert (run / name).exists()
    steps = _lines(run / "steps.jsonl")
    assert [s["step"] for s in steps] == [1, 2, 3]
    for s in steps:
        assert isinstance(s["agreement_gap"], float) and s["weight_version"] == s["step"] - 1
        assert len(s["prompts"]) == 2 and all(t != "mul" for t, _, _ in s["prompts"])
        assert isinstance(s["entropy_mean"], float) and s["entropy_mean"] >= 0
        assert set(s["shares_pct"]["0"]) >= {"generate", "train", "sync", "idle"}
    seen = [tuple(p) for s in steps for p in s["prompts"]]
    assert len(set(seen)) == len(seen)  # one pass: no problem repeats
    evals = _lines(run / "eval.jsonl")
    assert sorted({r["step"] for r in evals}) == [2, 3]  # every 2 steps and at the end
    assert {r["split"] for r in evals} == {"train_tasks", "held_out"}
    assert sum(r["n"] for r in evals if r["step"] == 3) == 3 * 2 * 2  # tasks x langs x seeds
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert s["steps"] == 3 and s["seeds"]["eval_first"] == 1_000_000_000
    assert isinstance(s["model_params"], int) and s["model_params"] > 0  # counted on meta
    assert set(s["eval_accuracy"]["3"]) == {"train_tasks", "held_out"}
    assert (run / "final" / "config.json").exists()

    res = runner.invoke(app, ["eval", str(run)])
    assert res.exit_code == 0, res.output
    rerun = [r for r in _lines(run / "eval.jsonl") if r["rerun"]]
    final = [r for r in evals if r["step"] == 3]
    assert [r["accuracy"] for r in rerun] == [r["accuracy"] for r in final]  # greedy, same weights

    res = runner.invoke(app, ["report", str(run), "--target", "0.0"])
    assert res.exit_code == 0, res.output
    header, row = res.output.strip().splitlines()[-2:]
    assert header.startswith("run\t") and row.startswith("smoke\t")


class _FakeRun:
    def __init__(self, calls, **kwargs):
        self.calls, self.summary = calls, {}
        calls.append(("init", kwargs))

    def log(self, data, step):
        self.calls.append(("log", step, data))

    def finish(self):
        self.calls.append(("finish", dict(self.summary)))


def test_wandb_mirrors_the_records(tmp_path, model_dir, monkeypatch):
    calls = []
    fake = types.ModuleType("wandb")
    fake.__spec__ = importlib.machinery.ModuleSpec("wandb", None)
    fake.init = lambda **kw: _FakeRun(calls, **kw)
    monkeypatch.setitem(sys.modules, "wandb", fake)
    path = _edit(_config(tmp_path, model_dir), "wb", run={"steps": 2, "save_final": False},
                 logging={"wandb": True, "wandb_mode": "offline"})
    assert runner.invoke(app, ["train", str(path)], catch_exceptions=False).exit_code == 0
    run = tmp_path / "runs" / "wb"
    init = calls[0][1]
    assert init["mode"] == "offline" and init["name"] == "wb" and init["resume"] == "allow"
    assert init["id"] == (run / "wandb_id.txt").read_text(encoding="utf-8")
    logs = [c for c in calls if c[0] == "log"]
    steps = _lines(run / "steps.jsonl")
    step_logs = [c for c in logs if "reward_mean" in c[2]]
    assert [c[1] for c in step_logs] == [1, 2]
    for (_, _, data), rec in zip(step_logs, steps):
        assert data["reward_mean"] == rec["reward_mean"] and "prompts" not in data
        assert data["agreement_gap"] == rec["agreement_gap"]
        assert data["shares_pct/0/train"] == rec["shares_pct"]["0"]["train"]
    evals = [c for c in logs if any(k.startswith("eval/") for k in c[2])]
    assert [c[1] for c in evals] == [2] and set(evals[0][2]) == {"eval/train_tasks",
                                                                 "eval/held_out"}
    assert calls[-1][0] == "finish" and calls[-1][1]["steps"] == 2


def test_new_run_in_a_used_dir_starts_over(tmp_path, model_dir, monkeypatch):
    from turbo_rl import controller

    calls = []
    fake = types.ModuleType("wandb")
    fake.__spec__ = importlib.machinery.ModuleSpec("wandb", None)
    fake.init = lambda **kw: _FakeRun(calls, **kw)
    monkeypatch.setitem(sys.modules, "wandb", fake)
    path = _edit(_config(tmp_path, model_dir), "again", run={"steps": 2, "save_final": False},
                 cluster={"checkpoint_every_steps": 1},
                 logging={"wandb": True, "wandb_mode": "offline"})
    assert runner.invoke(app, ["train", str(path)], catch_exceptions=False).exit_code == 0
    run = tmp_path / "runs" / "again"
    assert (run / "summary.json").exists()

    run_step = controller.StrictScheduler.run_step

    async def killed(self, step, rec):
        if step == 2:
            raise RuntimeError("killed")
        return await run_step(self, step, rec)

    monkeypatch.setattr(controller.StrictScheduler, "run_step", killed)
    assert "killed" in str(runner.invoke(app, ["train", str(path)]).exception)
    assert not (run / "summary.json").exists()  # the first run's summary is gone

    monkeypatch.setattr(controller.StrictScheduler, "run_step", run_step)
    assert runner.invoke(app, ["train", str(path), "--resume", str(run)],
                         catch_exceptions=False).exit_code == 0
    first, second, resumed = [c[1]["id"] for c in calls if c[0] == "init"]
    assert first != second == resumed


def test_save_final_off(tmp_path, model_dir):
    path = _edit(_config(tmp_path, model_dir), "nosave", run={"steps": 1, "save_final": False})
    assert runner.invoke(app, ["train", str(path)], catch_exceptions=False).exit_code == 0
    run = tmp_path / "runs" / "nosave"
    assert (run / "summary.json").exists() and not (run / "final").exists()

    evals = (run / "eval.jsonl").read_text(encoding="utf-8")
    res = runner.invoke(app, ["eval", str(run)])
    assert res.exit_code == 1 and "save_final" in res.output, res.output
    assert str(run / "final") in res.output
    assert (run / "eval.jsonl").read_text(encoding="utf-8") == evals


def test_strict_mechanisms_end_to_end(tmp_path, model_dir):
    path = _edit(_config(tmp_path, model_dir), "strict", run={"steps": 4},
                 rollout={"over_request": 1.5, "long_queue": True, "straggler_stop": True},
                 train={"tail_fill": True})
    res = runner.invoke(app, ["train", str(path)], catch_exceptions=False)
    assert res.exit_code == 0
    steps = _lines(tmp_path / "runs" / "strict" / "steps.jsonl")
    # 3 prompts asked for 2, one queued: after two such steps the queue holds a step of its own
    assert [s["cancelled_groups"] for s in steps] == [1, 1, 0, 1]
    assert [s["queued_prompts"] for s in steps] == [1, 2, 0, 1]
    trained = [tuple(p) for s in steps for p in s["prompts"]]
    assert len(trained) == len(set(trained)) == 8


def test_carryover_end_to_end(tmp_path, model_dir):
    path = _edit(_config(tmp_path, model_dir), "carry", mode="carryover", run={"steps": 5},
                 model={"lora": {"enabled": True, "rank": 4, "alpha": 8}},
                 rollout={"over_request": 1.5, "long_queue": True}, train={"tail_fill": True})
    res = runner.invoke(app, ["train", str(path)], catch_exceptions=False)
    assert res.exit_code == 0
    steps = _lines(tmp_path / "runs" / "carry" / "steps.jsonl")
    assert [s["weight_version"] for s in steps] == [0, 1, 2, 3, 4]
    assert steps[0]["lagged_token_share"] == 0
    assert all(0 <= s["lagged_token_share"] <= 1 for s in steps)
    assert all(len(s["prompts"]) == 2 for s in steps)
    # the final model has the adapter merged in, so it loads as a plain one
    run = tmp_path / "runs" / "carry"
    assert _weights(run).keys() == load_file(model_dir / "model.safetensors").keys()
    assert runner.invoke(app, ["eval", str(run)], catch_exceptions=False).exit_code == 0


def test_eval_of_a_qlora_run_serves_the_adapter_on_the_base(tmp_path, model_dir, monkeypatch):
    from turbo_rl import cli
    from turbo_rl.engine.hf import HFEngine

    path = _edit(_config(tmp_path, model_dir), "q", run={"steps": 1},
                 model={"lora": {"enabled": True, "rank": 4, "alpha": 8}})
    assert runner.invoke(app, ["train", str(path)], catch_exceptions=False).exit_code == 0
    run = tmp_path / "runs" / "q"
    for name in ("config.json", "model.safetensors"):  # QLoRA writes no merged model
        (run / "final" / name).unlink()

    def quantized(p):  # set after validation: the hf engine has no 4-bit path and ignores it
        cfg = load_config(p)
        cfg.model.quantize = "nf4"
        return cfg

    loaded, load = [], HFEngine.load_weights

    def spy(self, version, weights):
        weights = dict(weights)
        loaded.append((self.cfg.model.name, version, set(weights)))
        load(self, version, weights.items())

    monkeypatch.setattr(cli, "load_config", quantized)
    monkeypatch.setattr(HFEngine, "load_weights", spy)
    assert runner.invoke(app, ["eval", str(run)], catch_exceptions=False).exit_code == 0
    saved = load_file(run / "final" / "adapter" / "adapter_model.safetensors")
    assert loaded == [(str(model_dir), 1, set(saved))]


def test_carryover_full_finetune_with_drain(tmp_path, model_dir):
    path = _edit(_config(tmp_path, model_dir), "drain", mode="carryover", run={"steps": 3},
                 rollout={"over_request": 1.5}, train={"carryover_drain": True})
    check_implemented(load_config(path))
    res = runner.invoke(app, ["train", str(path)], catch_exceptions=False)
    assert res.exit_code == 0
    steps = _lines(tmp_path / "runs" / "drain" / "steps.jsonl")
    assert [s["weight_version"] for s in steps] == [0, 1, 2]
    assert all(s["agreement_gap"] is None or s["agreement_gap"] >= 0 for s in steps)


CURRICULUM = {"selector": "curriculum",
              "curriculum": {"window": 2, "min_groups": 1, "easy": 0.75, "readmit_after": 2}}


@pytest.mark.parametrize("lora, tasks, refill", [(False, {"selector": "adaptive"}, False),
                                                 (True, {"selector": "adaptive"}, False),
                                                 (False, CURRICULUM, True)])
def test_resume_equals_uninterrupted(tmp_path, model_dir, monkeypatch, lora, tasks, refill):
    from turbo_rl import controller

    base = _config(tmp_path, model_dir)
    keys = {"run": {"steps": 5}, "tasks": tasks, "rollout": {"refill": refill},
            "cluster": {"checkpoint_every_steps": 2},
            "model": {"lora": {"enabled": lora, "rank": 4, "alpha": 8}}}

    def score(pool, guards, group):  # the tiny model never earns a real reward
        for r in group:
            r.reward = float(r.token_ids[0] % 2)

    monkeypatch.setattr(controller, "score_group", score)
    whole, cut = _edit(base, "whole", **keys), _edit(base, "cut", **keys)
    assert runner.invoke(app, ["train", str(whole)], catch_exceptions=False).exit_code == 0

    run_step = controller.StrictScheduler.run_step

    async def killed(self, step, rec):
        if step == 4:
            raise RuntimeError("killed")
        return await run_step(self, step, rec)

    monkeypatch.setattr(controller.StrictScheduler, "run_step", killed)
    assert "killed" in str(runner.invoke(app, ["train", str(cut)]).exception)
    monkeypatch.setattr(controller.StrictScheduler, "run_step", run_step)
    runs = tmp_path / "runs"
    before = _lines(runs / "cut" / "steps.jsonl")
    assert [s["step"] for s in before] == [1, 2, 3]  # the checkpoint is of step 2
    res = runner.invoke(app, ["train", str(cut), "--resume", str(runs / "cut")],
                        catch_exceptions=False)
    assert res.exit_code == 0

    after = _lines(runs / "cut" / "steps.jsonl")
    assert [s["step"] for s in after] == [1, 2, 3, 4, 5] and after[:2] == before[:2]
    same = ("prompts", "reward_mean", "loss", "weight_version")
    assert [[s[k] for k in same] for s in after] == [
        [s[k] for k in same] for s in _lines(runs / "whole" / "steps.jsonl")]
    a, b = _weights(runs / "whole"), _weights(runs / "cut")
    assert all(torch.equal(a[k], b[k]) for k in a)
    start = load_file(model_dir / "model.safetensors")
    assert any(not torch.equal(a[k], start[k]) for k in a)
    assert _lines(runs / "whole" / "eval.jsonl") == _lines(runs / "cut" / "eval.jsonl")
    summary = json.loads((runs / "cut" / "summary.json").read_text(encoding="utf-8"))
    assert summary["steps"] == 5 and set(summary["eval_accuracy"]) == {"2", "4", "5"}
    if refill:  # zero groups were dropped, and replaced, on the way
        assert sum(s["dropped_zero_groups"] for s in after) > 0


def test_resume_auto_starts_then_resumes(tmp_path, model_dir, monkeypatch):
    from turbo_rl import controller

    base = _config(tmp_path, model_dir)
    keys = {"run": {"steps": 5}, "cluster": {"checkpoint_every_steps": 2}}

    def score(pool, guards, group):  # the tiny model never earns a real reward
        for r in group:
            r.reward = float(r.token_ids[0] % 2)

    monkeypatch.setattr(controller, "score_group", score)
    whole, cut = _edit(base, "whole", **keys), _edit(base, "cut", **keys)
    assert runner.invoke(app, ["train", str(whole)], catch_exceptions=False).exit_code == 0

    run_step = controller.StrictScheduler.run_step
    ran, kill = [], [4]

    async def killed(self, step, rec):
        if step in kill:
            raise RuntimeError("killed")
        ran.append(step)
        return await run_step(self, step, rec)

    monkeypatch.setattr(controller.StrictScheduler, "run_step", killed)
    command = ["train", str(cut), "--resume", "auto"]
    assert "killed" in str(runner.invoke(app, command).exception)
    assert ran == [1, 2, 3]  # no checkpoint yet: a new run; the checkpoint is of step 2
    ran.clear()
    kill.clear()
    assert runner.invoke(app, command, catch_exceptions=False).exit_code == 0
    assert ran == [3, 4, 5]

    runs = tmp_path / "runs"
    after, full = _lines(runs / "cut" / "steps.jsonl"), _lines(runs / "whole" / "steps.jsonl")
    assert [s["step"] for s in after] == [1, 2, 3, 4, 5]
    same = ("prompts", "reward_mean", "loss", "weight_version")
    assert [[s[k] for k in same] for s in after] == [[s[k] for k in same] for s in full]
    assert _lines(runs / "cut" / "eval.jsonl") == _lines(runs / "whole" / "eval.jsonl")
    a, b = _weights(runs / "whole"), _weights(runs / "cut")
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_resume_auto_keeps_damaged_checkpoints(tmp_path, model_dir, monkeypatch):
    path = _config(tmp_path, model_dir)
    run = tmp_path / "runs" / "smoke"
    (run / "checkpoints").mkdir(parents=True)
    files = [run / "checkpoints" / "step_00000002.pt", run / "steps.jsonl"]
    for f in files:
        f.write_bytes(b"damaged")
    with pytest.warns(UserWarning, match="skipping checkpoint step_00000002.pt"):
        res = runner.invoke(app, ["train", str(path), "--resume", "auto"])
    assert isinstance(res.exception, FileNotFoundError)
    assert [f.read_bytes() for f in files] == [b"damaged", b"damaged"]

    monkeypatch.chdir(tmp_path)  # ./auto is a directory, not the word
    res = runner.invoke(app, ["train", str(path), "--resume", "./auto"])
    assert isinstance(res.exception, FileNotFoundError)
    # the directory that failed tells ./auto apart: the run directory would fail too
    assert str(res.exception) == f"no checkpoint under {(tmp_path / 'auto').resolve()}"


def test_carryover_resume(tmp_path, model_dir, monkeypatch):
    """Not compared with an uninterrupted run: a carry-over run is not repeatable."""
    from turbo_rl import controller

    path = _edit(_config(tmp_path, model_dir), "cr", mode="carryover", run={"steps": 5},
                 model={"lora": {"enabled": True, "rank": 4, "alpha": 8}},
                 rollout={"over_request": 2.0}, cluster={"checkpoint_every_steps": 2})
    run = tmp_path / "runs" / "cr"
    run_step = controller.CarryoverScheduler.run_step

    async def killed(self, step, rec):
        if step == 4:
            raise RuntimeError("killed")
        return await run_step(self, step, rec)

    monkeypatch.setattr(controller.CarryoverScheduler, "run_step", killed)
    assert "killed" in str(runner.invoke(app, ["train", str(path)]).exception)
    monkeypatch.setattr(controller.CarryoverScheduler, "run_step", run_step)
    state = torch.load(run / "checkpoints" / "step_00000002.pt", weights_only=False)["scheduler"]
    torch.save(state, tmp_path / "scheduler.pt")
    torch.load(tmp_path / "scheduler.pt", weights_only=True)  # plain data only
    res = runner.invoke(app, ["train", str(path), "--resume", str(run)], catch_exceptions=False)
    assert res.exit_code == 0

    steps = _lines(run / "steps.jsonl")
    assert [s["step"] for s in steps] == [1, 2, 3, 4, 5]
    assert [s["weight_version"] for s in steps] == [0, 1, 2, 3, 4]
    # the saved answers are trained on first (how many there are depends on timing)
    problems = [g[0]["problem"] for g in state["buffer"][:2]]
    saved = [[p["task"], p["seed"], p["language"]] for p in problems]
    assert steps[2]["prompts"][:len(saved)] == saved


def test_samples(tmp_path, model_dir, monkeypatch):
    from turbo_rl import controller

    base = _config(tmp_path, model_dir)
    keys = {"cluster": {"checkpoint_every_steps": 2},
            "logging": {"sample_groups": 1, "sample_eval_problems": 1}}
    path = _edit(base, "s", run={"steps": 4, "save_final": False}, **keys)
    run = tmp_path / "runs" / "s"

    run_step = controller.StrictScheduler.run_step

    async def killed(self, step, rec):
        if step == 4:
            raise RuntimeError("killed")
        return await run_step(self, step, rec)

    monkeypatch.setattr(controller.StrictScheduler, "run_step", killed)
    assert "killed" in str(runner.invoke(app, ["train", str(path)]).exception)
    monkeypatch.setattr(controller.StrictScheduler, "run_step", run_step)
    assert runner.invoke(app, ["train", str(path), "--resume", str(run)],
                         catch_exceptions=False).exit_code == 0

    rows = _lines(run / "samples.jsonl")
    train = [r for r in rows if r["split"] is None]
    # one group of 4 answers per step; step 3, written before and after the kill, only once
    assert [r["step"] for r in train] == [s for s in (1, 2, 3, 4) for _ in range(4)]
    for s in _lines(run / "steps.jsonl"):
        group = [r for r in train if r["step"] == s["step"]]
        assert all([r["task"], r["seed"], r["language"]] == s["prompts"][0] for r in group)
        assert all(r["task_reward"] is not None and r["weight_version"] == s["weight_version"]
                   and r["tokens"] <= 12 for r in group)
    evals = [r for r in rows if r["split"] is not None]
    # evals at steps 2 and 4; 3 tasks x 2 languages, one problem each
    assert [r["step"] for r in evals] == [2] * 6 + [4] * 6

    off = _edit(base, "s", run={"steps": 1, "save_final": False})  # same dir, sampling off
    assert runner.invoke(app, ["train", str(off)], catch_exceptions=False).exit_code == 0
    assert not (run / "samples.jsonl").exists()


def test_samples_rewards_match_the_step_record(tmp_path, model_dir, monkeypatch):
    from turbo_rl import controller

    def score(pool, guards, group):  # the tiny model never earns a real reward
        for r in group:
            r.score = float(r.token_ids[0] % 2)
            r.reward = r.score + 0.5

    monkeypatch.setattr(controller, "score_group", score)
    path = _edit(_config(tmp_path, model_dir), "r", run={"steps": 2, "save_final": False},
                 logging={"sample_groups": 2})  # every group of a step
    assert runner.invoke(app, ["train", str(path)], catch_exceptions=False).exit_code == 0
    run = tmp_path / "runs" / "r"
    rows = _lines(run / "samples.jsonl")
    assert all(r["split"] is None and r["reward"] == r["task_reward"] + 0.5 for r in rows)
    # without logging.sample_tokens, a line has these fields and no others
    assert all(set(r) == {"step", "split", "task", "seed", "language", "text", "task_reward",
                          "reward", "tokens", "finish_reason", "weight_version"} for r in rows)
    for s in _lines(run / "steps.jsonl"):
        rewards = [r["reward"] for r in rows if r["step"] == s["step"]]
        assert len(rewards) == 8 and sum(rewards) / 8 == pytest.approx(s["reward_mean"])


def test_sample_tokens(tmp_path, model_dir, monkeypatch):
    from turbo_rl import controller
    from turbo_rl import eval as evaluation

    record, rollouts = evaluation.sample_record, []

    def keep(step, split, r, *args):
        rollouts.append(r)
        return record(step, split, r, *args)

    monkeypatch.setattr(controller, "sample_record", keep)  # training answers
    monkeypatch.setattr(evaluation, "sample_record", keep)  # evaluation answers
    path = _edit(_config(tmp_path, model_dir), "t", run={"steps": 2, "save_final": False},
                 logging={"sample_groups": 1, "sample_eval_problems": 1, "sample_tokens": True})
    assert runner.invoke(app, ["train", str(path)], catch_exceptions=False).exit_code == 0

    rows = _lines(tmp_path / "runs" / "t" / "samples.jsonl")
    tokenizer = controller.load_tokenizer(load_config(path))
    assert {r["split"] is None for r in rows} == {True, False}
    # the file has the lines in the order they were made
    for row, r in zip(rows, rollouts, strict=True):
        assert len(row["token_texts"]) == len(row["logprobs"]) == row["tokens"] == len(r.token_ids)
        assert row["token_texts"] == [tokenizer.decode([i]) for i in r.token_ids]
        assert row["logprobs"] == pytest.approx(r.logprobs, abs=5e-5)


def test_agreement_check_stops_run(tmp_path, model_dir):
    res = runner.invoke(app, ["train", str(_config(tmp_path, model_dir, agreement_max_gap=0.0))])
    assert res.exit_code != 0
    assert "agreement check failed" in str(res.exception)
    assert _lines(tmp_path / "runs" / "smoke" / "steps.jsonl") == []


def test_agreement_check_on_resume_warns_and_stops_only_on_nan(tmp_path, model_dir, monkeypatch):
    from turbo_rl import controller

    base = _config(tmp_path, model_dir)
    keys = {"cluster": {"checkpoint_every_steps": 1}}
    first = _edit(base, "res", run={"steps": 1, "save_final": False}, **keys)
    assert runner.invoke(app, ["train", str(first)], catch_exceptions=False).exit_code == 0
    run = tmp_path / "runs" / "res"

    # below any gap; loss.mismatch is stop, the default
    low = {"check": {"agreement_max_gap": -1.0}, **keys}
    more = _edit(base, "res", run={"steps": 2, "save_final": False}, **low)
    with pytest.warns(UserWarning, match="agreement check failed.*on a resumed run"):
        res = runner.invoke(app, ["train", str(more), "--resume", str(run)],
                            catch_exceptions=False)
    assert res.exit_code == 0
    assert [s["step"] for s in _lines(run / "steps.jsonl")] == [1, 2]

    res = runner.invoke(app, ["train", str(_edit(base, "new", **low))])
    assert "agreement check failed" in str(res.exception)

    monkeypatch.setattr(controller, "_gaps", lambda logps, done: [float("nan")])
    res = runner.invoke(app, ["train", str(more), "--resume", str(run)])
    assert "agreement check failed" in str(res.exception) and "nan" in str(res.exception)


def test_agreement_mismatch_correct_goes_on(tmp_path, model_dir):
    """`loss.mismatch: correct` warns at the failed check and weights the loss instead."""
    path = _edit(_config(tmp_path, model_dir, agreement_max_gap=0.0), "corr",
                 run={"steps": 2}, loss={"mismatch": "correct"})
    with pytest.warns(UserWarning, match="agreement check failed"):
        res = runner.invoke(app, ["train", str(path)], catch_exceptions=False)
    assert res.exit_code == 0
    steps = _lines(tmp_path / "runs" / "corr" / "steps.jsonl")
    assert len(steps) == 2
    # the tiny model's answers rarely reach the loss, so the values are in test_trainer.py
    assert all({"is_weight_mean", "is_masked_share", "mismatch_kl/0"} <= s.keys() for s in steps)


def test_eval_languages_narrows_eval_only(tmp_path, model_dir):
    from turbo_rl.eval import eval_sets
    from turbo_rl.tasks.jsonl import JsonlSource

    cfg = load_config(_config(tmp_path, model_dir))
    source = JsonlSource(cfg.tasks.path)
    full = {s: len(p) for s, _, p in eval_sets(cfg, source, ["add", "sub"])}
    cfg.eval.languages = ["it"]
    sets = eval_sets(cfg, source, ["add", "sub"])
    assert {s: len(p) for s, _, p in sets} == {s: n // 2 for s, n in full.items()}
    assert {p.language for _, _, ps in sets for p in ps} == {"it"}


def test_lost_worker_restarts_from_the_last_checkpoint(tmp_path, model_dir, monkeypatch):
    from turbo_rl import controller
    from turbo_rl.cluster.transport import WorkerLost

    base = _config(tmp_path, model_dir)
    keys = {"run": {"steps": 5}, "cluster": {"checkpoint_every_steps": 2, "max_restarts": 1}}

    def score(pool, guards, group):
        for r in group:
            r.reward = float(r.token_ids[0] % 2)

    monkeypatch.setattr(controller, "score_group", score)
    whole, cut = _edit(base, "whole", **keys), _edit(base, "cut", **keys)
    assert runner.invoke(app, ["train", str(whole)], catch_exceptions=False).exit_code == 0

    run_step, lost = controller.StrictScheduler.run_step, []

    async def dies_once(self, step, rec):
        if step == 4 and not lost:
            lost.append(step)
            raise WorkerLost("lost a worker: simulated")
        return await run_step(self, step, rec)

    monkeypatch.setattr(controller.StrictScheduler, "run_step", dies_once)
    with pytest.warns(UserWarning, match="restart 1 of 1, from step 2"):
        assert runner.invoke(app, ["train", str(cut)], catch_exceptions=False).exit_code == 0
    runs = tmp_path / "runs"
    same = ("prompts", "reward_mean", "loss", "weight_version")
    after, ref = _lines(runs / "cut" / "steps.jsonl"), _lines(runs / "whole" / "steps.jsonl")
    assert [[s[k] for k in same] for s in after] == [[s[k] for k in same] for s in ref]
    a, b = _weights(runs / "whole"), _weights(runs / "cut")
    assert all(torch.equal(a[k], b[k]) for k in a)
    summary = json.loads((runs / "cut" / "summary.json").read_text(encoding="utf-8"))
    assert summary["restarts"] == [{"after_step": 2, "error": "lost a worker: simulated"}]

    lost.clear()  # without restarts the error ends the run
    none = _edit(base, "none", run={"steps": 5}, cluster={"checkpoint_every_steps": 2})
    res = runner.invoke(app, ["train", str(none)])
    assert isinstance(res.exception, WorkerLost)


def _lose_at_step_2(monkeypatch, fails: int, error=RuntimeError):
    """Lose a worker at step 2, then fail the next `fails` starts with `error`.
    Returns the list of starts."""
    from turbo_rl import controller
    from turbo_rl.cluster.transport import WorkerLost

    run_step, make_backends = controller.StrictScheduler.run_step, controller.make_backends
    lost, starts = [], []

    async def dies_once(self, step, rec):
        if step == 2 and not lost:
            lost.append(step)
            raise WorkerLost("lost a worker: simulated")
        return await run_step(self, step, rec)

    def away(cfg, tokenizer):
        starts.append(1)
        if 1 < len(starts) <= 1 + fails:
            raise error(f"no GPU found, start {len(starts)}")
        return make_backends(cfg, tokenizer)

    monkeypatch.setattr(controller.StrictScheduler, "run_step", dies_once)
    monkeypatch.setattr(controller, "make_backends", away)
    monkeypatch.setattr(controller, "RESTART_PAUSE_S", 0.01)
    return starts


@pytest.mark.parametrize("wait", [60, 0])
def test_restart_waits_for_the_workers(tmp_path, model_dir, monkeypatch, wait):
    path = _edit(_config(tmp_path, model_dir), "back", run={"steps": 3},
                 cluster={"checkpoint_every_steps": 1, "max_restarts": 1,
                          "restart_wait_seconds": wait})
    starts = _lose_at_step_2(monkeypatch, fails=2)
    with pytest.warns(UserWarning) as seen:
        res = runner.invoke(app, ["train", str(path)])
    failed = [str(w.message) for w in seen if "to start the workers again" in str(w.message)]
    if not wait:  # one try
        assert str(res.exception) == "no GPU found, start 2" and len(starts) == 2
        assert not failed
        return
    assert res.exit_code == 0, res.exception
    assert len(starts) == 4 and len(failed) == 2 and "no GPU found, start 3" in failed[1]
    assert failed[0].startswith("restart 1: try 1 ")  # differs between restarts
    run = tmp_path / "runs" / "back"
    assert [s["step"] for s in _lines(run / "steps.jsonl")] == [1, 2, 3]
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["restarts"] == [{"after_step": 1, "error": "lost a worker: simulated"}]


@pytest.mark.parametrize("kind", ["RuntimeError", "WorkerLost"])
def test_restart_gives_up_when_the_time_is_over(tmp_path, model_dir, monkeypatch, kind):
    from turbo_rl.cluster.transport import WorkerLost

    path = _edit(_config(tmp_path, model_dir), "gone", run={"steps": 3},
                 cluster={"checkpoint_every_steps": 1, "max_restarts": 2,
                          "restart_wait_seconds": 0.2})
    error = WorkerLost if kind == "WorkerLost" else RuntimeError
    starts = _lose_at_step_2(monkeypatch, fails=10_000, error=error)
    with pytest.warns(UserWarning) as seen:
        res = runner.invoke(app, ["train", str(path)])
    assert len(starts) > 2
    assert str(res.exception) == f"no GPU found, start {len(starts)}"
    assert isinstance(res.exception, error)
    said = [str(w.message) for w in seen]
    assert any("to start the workers again" in m for m in said)
    assert len([m for m in said if "; restart " in m]) == 1  # no second restart


def test_first_start_is_not_retried(tmp_path, model_dir, monkeypatch):
    from turbo_rl import controller

    starts = []

    def broken(cfg, tokenizer):
        starts.append(1)
        raise RuntimeError("wrong config")

    monkeypatch.setattr(controller, "make_backends", broken)
    path = _edit(_config(tmp_path, model_dir), "first",
                 cluster={"max_restarts": 1, "restart_wait_seconds": 60})
    res = runner.invoke(app, ["train", str(path)])
    assert str(res.exception) == "wrong config" and len(starts) == 1


def test_workers_that_never_came_up_are_not_waited_for(tmp_path, model_dir, monkeypatch):
    from turbo_rl import controller
    from turbo_rl.cluster.transport import WorkerLost

    starts = []

    def exits(cfg, tokenizer):  # a worker process that exits during startup
        starts.append(1)
        raise WorkerLost("lost a worker: exited")

    monkeypatch.setattr(controller, "make_backends", exits)
    monkeypatch.setattr(controller, "RESTART_PAUSE_S", 0.01)
    path = _edit(_config(tmp_path, model_dir), "never",
                 cluster={"max_restarts": 1, "restart_wait_seconds": 60})
    with pytest.warns(UserWarning, match="restart 1 of 1, from the start"):
        res = runner.invoke(app, ["train", str(path)])
    assert isinstance(res.exception, WorkerLost) and len(starts) == 2  # max_restarts, no wait


@pytest.mark.parametrize("how", ["restart", "resume"])
def test_tracker_gets_each_step_once(tmp_path, model_dir, monkeypatch, how):
    from turbo_rl import controller
    from turbo_rl.cluster.transport import WorkerLost

    calls = []
    fake = types.ModuleType("wandb")
    fake.__spec__ = importlib.machinery.ModuleSpec("wandb", None)
    fake.init = lambda **kw: _FakeRun(calls, **kw)
    monkeypatch.setitem(sys.modules, "wandb", fake)
    path = _edit(_config(tmp_path, model_dir), "once", run={"steps": 5, "save_final": False},
                 cluster={"checkpoint_every_steps": 2, "max_restarts": int(how == "restart")},
                 eval={"every_steps": 1},  # so step 3 and its eval both run twice
                 logging={"wandb": True, "wandb_mode": "offline"})
    run = tmp_path / "runs" / "once"
    run_step, lost = controller.StrictScheduler.run_step, []

    async def dies_once(self, step, rec):
        if step == 4 and not lost:
            lost.append(step)
            raise WorkerLost("lost a worker: simulated")
        return await run_step(self, step, rec)

    def sent(prefix):
        return [c[1] for c in calls if c[0] == "log" and any(k.startswith(prefix) for k in c[2])]

    def check():
        assert sent("reward_mean") == [1, 2, 3, 4, 5]
        assert [s["step"] for s in _lines(run / "steps.jsonl")] == [1, 2, 3, 4, 5]
        evals = sorted({r["step"] for r in _lines(run / "eval.jsonl")})
        assert sent("eval/") == evals

    monkeypatch.setattr(controller.StrictScheduler, "run_step", dies_once)
    if how == "restart":
        with pytest.warns(UserWarning, match="restart 1 of 1, from step 2"):
            res = runner.invoke(app, ["train", str(path)], catch_exceptions=False)
    else:
        assert isinstance(runner.invoke(app, ["train", str(path)]).exception, WorkerLost)
        res = runner.invoke(app, ["train", str(path), "--resume", str(run)],
                            catch_exceptions=False)
    assert res.exit_code == 0
    check()

    calls.clear()  # a new run in the same directory sends from step 1 again
    assert runner.invoke(app, ["train", str(path)], catch_exceptions=False).exit_code == 0
    check()


def test_eval_at_start_and_weight_versions(tmp_path, model_dir):
    path = _edit(_config(tmp_path, model_dir), "start", run={"steps": 2, "save_final": False},
                 eval={"at_start": True})
    assert runner.invoke(app, ["train", str(path)], catch_exceptions=False).exit_code == 0
    run = tmp_path / "runs" / "start"
    rows = _lines(run / "eval.jsonl")
    assert sorted({r["step"] for r in rows}) == [0, 2]
    assert {r["weight_version"] for r in rows if r["step"] == 0} == {0}
    later = {r["weight_version"] for r in rows if r["step"] == 2}
    assert len(later) == 1 and isinstance(later.pop(), int)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert set(summary["eval_accuracy"]) == {"0", "2"}
