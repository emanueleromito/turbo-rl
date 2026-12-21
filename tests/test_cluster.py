"""Multi-GPU and multi-machine paths on CPU: worker processes over TCP loopback, hf backend."""

import asyncio
import json
import os
import shlex
import signal
import subprocess
import sys
import time

import pytest
import torch

from conftest import write_jsonl
from turbo_rl.cluster import launcher
from turbo_rl.cluster.launcher import assign_ranks, make_cluster, shift_events
from turbo_rl.cluster.transport import Hub, Link, pack, split_address, unpack
from turbo_rl.config import Config
from turbo_rl.controller import load_tokenizer
from turbo_rl.engine.base import Rollout
from turbo_rl.tasks.base import Problem
from turbo_rl.trainer.ddp import Trainer

PROBLEM = Problem("add", 3, "en", "[en] add: 3+3=?", "Answer in <answer></answer>.")


def _config(tmp_path, model_dir, **cluster):
    data = write_jsonl(tmp_path / "tasks.jsonl", ["add"], ["en"], range(8))
    return Config.model_validate({
        "run": {"name": "c", "steps": 3, "output_dir": str(tmp_path / "runs")},
        "model": {"name": str(model_dir)},
        "rollout": {"backend": "hf", "group_size": 4, "prompts_per_step": 2,
                    "max_new_tokens": 12, "over_request": 1.0},
        "train": {"learning_rate": 1e-3, "warmup_steps": 1, "micro_batch": 4,
                  "max_grad_norm": 1e9},
        "tasks": {"source": "jsonl", "path": str(data)},
        "rewards": {"min_working_chars": 0},
        "cluster": cluster,
    })


def _alive(pid: int) -> bool:
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True,
                             text=True).stdout
        return str(pid) in out.split()
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _rollouts(n):
    """A fixed batch with unequal lengths and some answers out of the loss."""
    gen = torch.Generator().manual_seed(0)
    out = []
    for i in range(n):
        ids = torch.randint(0, 200, (3 + 2 * i,), generator=gen).tolist()
        out.append(Rollout(PROBLEM, i // 4, ids, [-5.0] * len(ids), "", 0, "stop", 0.0, i != 2))
    return out, [1.0, -1.0, 0.5, 0.0, 2.0, -0.7, 0.3][:n]


async def _wait_until(condition, timeout=30):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out"
        await asyncio.sleep(0.02)


# -- transport ---------------------------------------------------------------------------------

def test_message_round_trip():
    t = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    msg = {"a": [1, 2.5, None, "x"], 3: (1, (2,)), "t": t, "empty": torch.empty(0, 2),
           "scalar": torch.tensor(4.0), "r": Rollout(PROBLEM, 1, [1], [-0.5], "é", 0, "stop")}
    out = unpack(pack(msg))
    assert out["a"] == msg["a"] and out[3] == msg[3] and out["r"] == msg["r"]
    assert torch.equal(out["t"], t) and out["t"].dtype == torch.bfloat16
    assert out["empty"].shape == (0, 2) and out["scalar"].item() == 4.0
    with pytest.raises(TypeError):
        pack(object())


def test_split_address():
    assert split_address("host:5555") == ("host", 5555)
    with pytest.raises(ValueError):
        split_address("5555")


def _link(hub, token, lost, timeout_s=30):
    info = {"host": "h", "ip": "127.0.0.1", "gpu": 0, "pid": 0, "free_port": 1}
    return Link(f"127.0.0.1:{hub.port}", token, info, lambda *a: None, lost.append,
                lambda: None, timeout_s)


def test_bad_token_is_rejected():
    hub, lost = Hub("127.0.0.1:0", "good", 1), []
    bad = _link(hub, "bad", lost)
    try:
        with pytest.raises(RuntimeError, match="only 0 of 1 workers"):
            hub.wait_for_workers(1.5)
        assert "bad token" in lost[0]
        good = _link(hub, "good", [])
        hub.wait_for_workers(10)
        assert abs(hub.peers[0].clock_offset) < 0.1  # same machine, same clock
        good.close()
    finally:
        bad.close()
        hub.close()


def test_silent_worker_is_lost():
    hub = Hub("127.0.0.1:0", "t", 1, timeout_s=2.0)
    link = _link(hub, "t", [])
    try:
        hub.wait_for_workers(10)
        future = hub.call(0, "never_answered")
        link.close()  # goes away without a word
        with pytest.raises(RuntimeError, match="lost worker 0 .*no message for 2 s"):
            future.result(10)
        with pytest.raises(RuntimeError, match="lost worker 0"):
            hub.call(0, "x")
    finally:
        hub.close()


def test_worker_notices_a_lost_controller():
    hub, lost = Hub("127.0.0.1:0", "t", 1), []
    link = _link(hub, "t", lost, timeout_s=2.0)
    try:
        hub.wait_for_workers(10)
        hub._close_socket()  # no "stop" message
        end = time.monotonic() + 10
        while not lost and time.monotonic() < end:
            time.sleep(0.05)
        assert "no message from the controller" in lost[0]
    finally:
        link.close()


# -- pure functions ----------------------------------------------------------------------------

def test_assign_ranks():
    assert assign_ranks([0, 0, 1, 1], 2) == [0, 0, 1, 1]  # nothing moves
    assert assign_ranks([0, 0, 0, 1], 2) == [0, 0, 1, 1]  # one moves
    assert assign_ranks([1, 1, 1], 2) == [1, 1, 0]
    assert assign_ranks([None] * 5, 3) == [0, 0, 1, 1, 2]
    assert assign_ranks([], 2) == []


def test_shift_events():
    events = [["interval", "train", 105.0, 107.0], ["slots", 106.0, 3, 8]]
    assert shift_events(1, events, 100.0) == [
        {"gpu": 1, "kind": "train", "start": 5.0, "end": 7.0},
        {"gpu": 1, "kind": "slots", "t": 6.0, "busy": 3, "max_slots": 8}]


def test_command_lines(tmp_path, monkeypatch):
    argv = launcher.worker_command("10.0.0.1:5555", 2)
    assert argv[0] == sys.executable
    assert argv[1:] == ["-m", "turbo_rl.cli", "worker", "--controller", "10.0.0.1:5555",
                        "--gpu", "2"]
    ssh = launcher.ssh_command("user@node2", argv)
    assert ssh[:4] == ["ssh", "-o", "BatchMode=yes", "user@node2"]
    assert ssh[4].startswith("read -r TURBO_RL_TOKEN && export TURBO_RL_TOKEN && cd ")
    assert ssh[4].endswith("exec " + shlex.join(argv))
    srun = launcher.srun_command("10.0.0.1:5555", 2, 4)
    assert srun[0] == "srun" and "--ntasks=8" in srun and "--ntasks-per-node=4" in srun
    assert srun[-1].startswith("exec ") and srun[-1].endswith('--gpu "$SLURM_LOCALID"')
    hosts = tmp_path / "hosts"
    hosts.write_text("node1\n\n# spare\nuser@node2\n")
    assert launcher.read_hosts(hosts) == ["node1", "user@node2"]
    with pytest.raises(ValueError, match="hosts_file"):
        launcher.read_hosts(None)


# -- whole clusters ----------------------------------------------------------------------------

def _run_steps(engine, trainer, steps):
    async def go():
        for step in range(steps):
            groups = await asyncio.gather(*[engine.generate(PROBLEM, 4, step * 2 + j, j)
                                            for j in range(2)])
            for g in groups:
                assert len(g) == 4 and len({tuple(r.token_ids) for r in g}) > 1
                assert {r.version for r in g} == {step}
                assert all(r.reward is not None for r in g)
            flat = [r for g in groups for r in g]
            assert sorted(r.rank for r in flat) == [0] * 4 + [1] * 4
            out = trainer.step(flat, [1.0, -1.0] * 4)
            assert out["trained_tokens"] == sum(len(r.token_ids) for r in flat if r.in_loss)
            engine.load_weights(trainer.version, trainer.weights())
        return flat

    return asyncio.run(go())


def test_two_machines_three_steps(tmp_path, model_dir, monkeypatch):
    """Two hosts in the hosts file; the ssh command runs the worker here instead."""
    hosts = tmp_path / "hosts"
    hosts.write_text("127.0.0.1\nlocalhost\n")
    seen = []

    def fake_ssh(host, argv):
        seen.append(host)
        code = ("import os,sys,subprocess; os.environ['TURBO_RL_TOKEN']=sys.stdin.readline()"
                ".strip(); sys.exit(subprocess.call(sys.argv[1:]))")
        return [sys.executable, "-c", code, *argv]

    monkeypatch.setattr(launcher, "ssh_command", fake_ssh)
    monkeypatch.setattr(launcher, "gpu_count", lambda host: 1)
    cfg = _config(tmp_path, model_dir, launcher="ssh", hosts_file=str(hosts),
                  controller_port=launcher_port())
    engine, trainer = make_cluster(cfg)
    pids = [p.info["pid"] for p in engine.hub.peers]
    try:
        assert engine.max_slots == 8
        _run_steps(engine, trainer, 3)
        assert trainer.version == 3
        trainer.save_pretrained(tmp_path / "final")
    finally:
        engine.close()
    assert seen == ["127.0.0.1", "localhost"]
    assert not any(_alive(p) for p in pids)
    assert (tmp_path / "final" / "config.json").exists()
    events = [json.loads(x) for x in open(tmp_path / "runs" / "c" / "events.jsonl")]
    assert {(e["gpu"], e["kind"]) for e in events} == {
        (g, k) for g in (0, 1) for k in ("generate", "train", "sync", "slots")}


def launcher_port():
    from turbo_rl.cluster.worker import _free_port

    return _free_port()


def test_two_ranks_match_one_process(tmp_path, model_dir):
    cfg = _config(tmp_path, model_dir)
    # No padding: under bf16 other micro-batches alone move the gradients by up to 4e-4,
    # also within one process (5e-8 in float32).
    cfg.train.micro_batch = 1
    batch, adv = _rollouts(7)
    single = Trainer(cfg, load_tokenizer(cfg))
    lp = single.logps(batch)
    single.step(batch, adv)
    engine, trainer = make_cluster(cfg, workers=2)
    try:
        for a, b in zip(trainer.logps(batch), lp, strict=True):
            assert a == pytest.approx(b, abs=1e-4)
        # in two calls, the second with fewer rollouts than ranks
        trainer.accumulate(batch[:6], adv[:6])
        trainer.accumulate(batch[6:], adv[6:])
        trainer.finish_step()
        state = trainer.state_dict()
        # after one step from zero, exp_avg is 0.1 times the gradient
        ours = _exp_avg(state)
        theirs = [s["exp_avg"] for _, s in sorted(single.opt.state_dict()["state"].items())]
        assert len(ours) == len(theirs) and max(t.abs().max() for t in theirs) > 1e-3
        for a, b in zip(ours, theirs):
            assert (a - b).abs().max() * 10 < 1e-4
        trainer.step(batch, adv)
        after = trainer.logps(batch)
        trainer.load_state_dict(state)
        assert trainer.version == 1
        trainer.step(batch, adv)
        assert trainer.logps(batch) == after  # the state restores every rank
    finally:
        engine.close()


def _exp_avg(state) -> list:
    """The optimizer's first moments, wherever the trainer's state dict keeps them."""
    opt = next(v for v in state.values()
               if isinstance(v, dict) and set(v) == {"state", "param_groups"})
    return [s["exp_avg"] for _, s in sorted(opt["state"].items())]


def test_lost_worker_stops_the_run(tmp_path, model_dir):
    cfg = _config(tmp_path, model_dir)
    cfg.rollout.max_new_tokens = 900  # still generating when a worker dies
    engine, _ = make_cluster(cfg, workers=2)
    pids = [p.info["pid"] for p in engine.hub.peers]

    async def go():
        task = asyncio.ensure_future(engine.generate(PROBLEM, 4, 1, 0))
        await _wait_until(lambda: engine.busy_slots() > 0)
        os.kill(pids[1], signal.SIGTERM)
        await asyncio.wait_for(task, 30)

    try:
        with pytest.raises(RuntimeError, match="lost a worker: .* exited with code"):
            asyncio.run(go())
        with pytest.raises(RuntimeError, match="lost a worker"):
            engine.busy_slots()
    finally:
        engine.close()
    assert not any(_alive(p) for p in pids)


def test_cancel_and_progress(tmp_path, model_dir):
    cfg = _config(tmp_path, model_dir)
    cfg.rollout.max_new_tokens = 900
    engine, _ = make_cluster(cfg, workers=2)

    async def go():
        task = asyncio.ensure_future(engine.generate(PROBLEM, 5, 1, 0))
        await _wait_until(lambda: sum(n for n, _ in engine.progress(1) or []) > 10)
        assert len(engine.progress(1)) == 5
        engine.cancel(1)
        group = await asyncio.wait_for(task, 30)
        assert len(group) == 5 and any(r.finish_reason == "cancelled" for r in group)
        assert engine.progress(1) is None
        assert len(await engine.generate(PROBLEM, 1, 2, 0, greedy=True, max_new_tokens=3)) == 1

    try:
        asyncio.run(go())
    finally:
        engine.close()


def test_worker_error_reaches_the_controller(tmp_path, model_dir):
    cfg = _config(tmp_path, model_dir)
    cfg.model.name = str(tmp_path / "no_such_model")
    with pytest.raises(RuntimeError, match="worker . .*failed"):
        make_cluster(cfg, workers=2)


def test_worker_needs_the_token(monkeypatch):
    from typer.testing import CliRunner

    from turbo_rl.cli import app

    monkeypatch.delenv("TURBO_RL_TOKEN", raising=False)
    res = CliRunner().invoke(app, ["worker", "--controller", "127.0.0.1:1", "--gpu", "0"])
    assert res.exit_code != 0 and "TURBO_RL_TOKEN" in str(res.exception)


def test_train_and_resume_through_the_controller(tmp_path, model_dir, monkeypatch):
    from safetensors.torch import load_file

    from turbo_rl import controller

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)  # two workers, on the CPU
    clusters, make = [], launcher.make_cluster
    monkeypatch.setattr(launcher, "make_cluster",
                        lambda *a: clusters.append(make(*a)) or clusters[-1])

    def score(pool, guards, group):  # the random model never answers right: reward its tokens
        for r in group:
            r.reward, r.in_loss = float(sum(r.token_ids) % 2), bool(r.token_ids)

    monkeypatch.setattr(controller, "score_group", score)

    def config(name):
        cfg = _config(tmp_path, model_dir, checkpoint_every_steps=2)
        cfg.run.name, cfg.eval.seeds_per_task = name, 0
        cfg.tasks.items_per_task, cfg.check.agreement_samples = 8, 8
        # One group per step: with more, the order they finish in changes the micro-batches, and
        # two uninterrupted runs already differ by bf16 rounding.
        cfg.rollout.prompts_per_step, cfg.train.tail_fill = 1, False
        return cfg

    whole = controller.train(config("whole"))
    run_step = controller.StrictScheduler.run_step

    async def killed(self, step, rec):
        if step == 3:
            raise RuntimeError("killed")
        return await run_step(self, step, rec)

    with monkeypatch.context() as m:
        m.setattr(controller.StrictScheduler, "run_step", killed)
        with pytest.raises(RuntimeError, match="killed"):
            controller.train(config("cut"))
    before = (tmp_path / "runs" / "cut" / "events.jsonl").read_text(encoding="utf-8")
    cut = controller.train(config("cut"), tmp_path / "runs" / "cut")

    start, a, b = (load_file(d / "model.safetensors")
                   for d in (model_dir, whole / "final", cut / "final"))
    assert any(not torch.equal(start[k], a[k]) for k in a)
    assert all(torch.equal(a[k], b[k]) for k in a)
    steps = [json.loads(x) for x in open(cut / "steps.jsonl", encoding="utf-8")]
    assert [s["step"] for s in steps] == [1, 2, 3]
    assert all(s["forwarded_rollouts"] > 0 for s in steps)
    assert all(set(s["shares_pct"]) == {"0", "1"} for s in steps)
    after = (cut / "events.jsonl").read_text(encoding="utf-8")
    assert before and after.startswith(before) and len(after) > len(before)  # resume appends

    lora = config("lora")
    lora.model.lora.enabled, lora.model.lora.rank = True, 4
    final = load_file(controller.train(lora) / "final" / "model.safetensors")
    assert final.keys() == start.keys()  # the adapter is merged: a plain model
    assert any(not torch.equal(start[k], final[k]) for k in final)
    assert len(clusters) == 4
    pids = [p.info["pid"] for engine, _ in clusters for p in engine.hub.peers]
    assert len(pids) == 8 and not any(_alive(p) for p in pids)
