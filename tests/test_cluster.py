"""Multi-GPU and multi-machine paths on CPU: worker processes over TCP loopback, hf backend."""

import asyncio
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
import yaml

from conftest import write_jsonl
from turbo_rl.cluster import launcher
from turbo_rl.cluster.launcher import assign_ranks, make_cluster, shift_events
from turbo_rl.cluster.transport import Hub, Link, pack, split_address, unpack
from turbo_rl.config import Config
from turbo_rl.controller import load_tokenizer
from turbo_rl.engine.base import Rollout
from turbo_rl.tasks.base import Problem
from turbo_rl.trainer.ddp import Trainer

PROBLEM = Problem("add", 3, "en", 0, "[en] add: 3+3=?", "Answer in <answer></answer>.")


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
        # bytes: tasklist's messages are localized, in a code page text mode may fail to decode
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                             capture_output=True).stdout
        return str(pid).encode() in out.split()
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


def test_worker_waits_for_a_controller_that_binds_late():
    port, lost = launcher_port(), []
    info = {"host": "h", "ip": "127.0.0.1", "gpu": 0, "pid": 0, "free_port": 1}
    link = Link(f"127.0.0.1:{port}", "t", info, lambda *a: None, lost.append, lambda: None,
                timeout_s=3.0, start_timeout_s=60.0)
    hub = None
    try:
        time.sleep(4.0)  # longer than timeout_s
        assert not lost
        hub = Hub(f"127.0.0.1:{port}", "t", 1)
        hub.wait_for_workers(10)
        assert not lost
        hub._close_socket()  # no "stop" message
        end = time.monotonic() + 20  # well under start_timeout_s
        while not lost and time.monotonic() < end:
            time.sleep(0.05)
        assert lost and "no message from the controller for 3 s" in lost[0]
    finally:
        link.close()
        if hub:
            hub.close()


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


def test_failed_start_leaves_no_process_and_a_free_port(tmp_path, model_dir, monkeypatch):
    """One worker dies while the other is still starting: both are gone afterwards."""
    hosts = tmp_path / "hosts"
    hosts.write_text("127.0.0.1\nlocalhost\n")
    started = []

    class Seen(launcher.Processes):
        def stop(self, timeout_s):
            started.extend(proc for _, proc in self.running)
            super().stop(timeout_s)

    def fake_ssh(host, argv):
        code = "import sys, time; sys.stdin.readline(); time.sleep(float(sys.argv[1]))"
        return [sys.executable, "-c", code, "0" if host == "localhost" else "600"]

    monkeypatch.setattr(launcher, "Processes", Seen)
    monkeypatch.setattr(launcher, "ssh_command", fake_ssh)
    monkeypatch.setattr(launcher, "gpu_count", lambda host: 1)
    monkeypatch.setattr(launcher, "STOP_TIMEOUT_S", 1.0)
    port = launcher_port()
    cfg = _config(tmp_path, model_dir, launcher="ssh", hosts_file=str(hosts),
                  controller_port=port)
    with pytest.raises(RuntimeError, match="lost a worker"):
        make_cluster(cfg)
    assert len(started) == 2 and all(proc.poll() is not None for proc in started)
    with socket.socket() as s:
        s.bind(("0.0.0.0", port))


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


def test_gpu_must_be_a_number_or_all():
    from typer.testing import CliRunner

    from turbo_rl.cli import app

    res = CliRunner().invoke(app, ["worker", "--controller", "127.0.0.1:1", "--gpu", "x"])
    assert res.exit_code == 2


def test_gpu_all_stops_the_others_when_one_worker_fails(monkeypatch):
    from typer.testing import CliRunner

    from turbo_rl.cli import app

    def command(address, gpu, wait_s=None):
        code = "import sys, time; time.sleep(600) if sys.argv[1] == '0' else sys.exit(3)"
        return [sys.executable, "-c", code, str(gpu)]

    started, popen = [], subprocess.Popen

    def spy(*args, **kw):
        started.append(popen(*args, **kw))
        return started[-1]

    monkeypatch.setenv("TURBO_RL_TOKEN", "t")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(launcher, "worker_command", command)
    monkeypatch.setattr(subprocess, "Popen", spy)
    res = CliRunner().invoke(app, ["worker", "--controller", "127.0.0.1:1", "--gpu", "all"])
    assert res.exit_code == 3
    assert len(started) == 2 and all(p.poll() is not None for p in started)


def test_gpu_all_starts_a_worker_per_gpu(tmp_path, model_dir, monkeypatch):
    """The command runs as its own process with two GPUs faked; its workers run on the CPU."""
    port = launcher_port()
    cfg = _config(tmp_path, model_dir, launcher="external", controller_port=port, workers=2)
    monkeypatch.setenv("TURBO_RL_TOKEN", "shared-secret")
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    code = ("import torch; torch.cuda.device_count = lambda: 2; "
            "from turbo_rl.cli import app; app()")
    parent = subprocess.Popen(
        [sys.executable, "-c", code, "worker", "--controller", f"127.0.0.1:{port}",
         "--gpu", "all", "--wait", "120"], env=env, stdin=subprocess.DEVNULL)
    try:
        engine, trainer = make_cluster(cfg)
        pids = [p.info["pid"] for p in engine.hub.peers]
        try:
            assert sorted(p.info["gpu"] for p in engine.hub.peers) == [0, 1]
            _run_steps(engine, trainer, 1)
        finally:
            engine.close()
        assert parent.wait(60) == 0
        assert not any(_alive(p) for p in pids)
    finally:
        if parent.poll() is None:
            parent.terminate()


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


def test_killed_worker_restarts_the_run(tmp_path, model_dir, monkeypatch):
    from turbo_rl import controller

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)  # two workers, on the CPU
    clusters, make = [], launcher.make_cluster
    monkeypatch.setattr(launcher, "make_cluster",
                        lambda *a: clusters.append(make(*a)) or clusters[-1])
    cfg = _config(tmp_path, model_dir, checkpoint_every_steps=2, max_restarts=1)
    cfg.run.save_final, cfg.eval.seeds_per_task, cfg.check.agreement_samples = False, 0, 8
    cfg.tasks.items_per_task = 8
    run_step, killed = controller.StrictScheduler.run_step, []

    async def kill_at_3(self, step, rec):
        if step == 3 and not killed:
            killed.append(self.engine.hub.peers[1].info["pid"])
            os.kill(killed[0], signal.SIGTERM)
        return await run_step(self, step, rec)

    monkeypatch.setattr(controller.StrictScheduler, "run_step", kill_at_3)
    with pytest.warns(UserWarning, match="lost a worker.*restart 1 of 1, from step 2"):
        run = controller.train(cfg)
    steps = [json.loads(x) for x in open(run / "steps.jsonl", encoding="utf-8")]
    assert [s["step"] for s in steps] == [1, 2, 3]
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert [r["after_step"] for r in summary["restarts"]] == [2]
    assert len(clusters) == 2
    pids = [p.info["pid"] for engine, _ in clusters for p in engine.hub.peers]
    assert not any(_alive(p) for p in pids)


# -- launchers with fake ssh and Slurm tools ---------------------------------------------------

def _bash():
    """A working bash, or None (on Windows `bash.exe` may be a WSL stub without a distro)."""
    import shutil

    path = shutil.which("bash")
    try:
        ok = path and subprocess.run([path, "-c", "echo ok"], capture_output=True, text=True,
                                     timeout=30).stdout.strip() == "ok"
    except (OSError, subprocess.TimeoutExpired):
        ok = False
    return path if ok else None


needs_bash = pytest.mark.skipif(_bash() is None, reason="needs bash")


def test_gpu_count_reads_nvidia_smi(monkeypatch):
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        out = "0\n1\n" if argv[3] == "two" else ""
        return subprocess.CompletedProcess(argv, 0 if out else 255, out, "no route")

    monkeypatch.setattr(launcher.subprocess, "run", run)
    assert launcher.gpu_count("two") == 2
    assert calls[0][:4] == ["ssh", "-o", "BatchMode=yes", "two"] and "nvidia-smi" in calls[0]
    with pytest.raises(RuntimeError, match="no GPU found on down: no route"):
        launcher.gpu_count("down")


@needs_bash
def test_real_ssh_command_through_a_fake_ssh(tmp_path, model_dir, monkeypatch):
    """The remote shell line `ssh_command` builds, run by bash as sshd would run it: the token
    must arrive whole through stdin (no "\\r" from a Windows pipe) and the worker must start."""
    hosts = tmp_path / "hosts"
    hosts.write_text("127.0.0.1\nlocalhost\n")
    bash, real, seen = _bash(), launcher.ssh_command, []

    def fake_ssh(host, argv):
        cmd = real(host, argv)
        assert cmd[:4] == ["ssh", "-o", "BatchMode=yes", host]
        seen.append(host)
        return [bash, "-c", cmd[4]]  # what sshd does with the remote command

    monkeypatch.setattr(launcher, "ssh_command", fake_ssh)
    monkeypatch.setattr(launcher, "gpu_count", lambda host: 1)
    cfg = _config(tmp_path, model_dir, launcher="ssh", hosts_file=str(hosts),
                  controller_port=launcher_port())
    engine, trainer = make_cluster(cfg)
    try:
        assert engine.max_slots == 8 and seen == ["127.0.0.1", "localhost"]
        _run_steps(engine, trainer, 1)
    finally:
        engine.close()


FAKE_SRUN = '''
import os, subprocess, sys
args = sys.argv[1:]
opts = dict(a[2:].split("=", 1) for a in args if a.startswith("--") and "=" in a)
assert args[-3:-1] == ["bash", "-c"] and opts["export"] == "ALL", args
nodes, per_node = int(opts["nodes"]), int(opts["ntasks-per-node"])
assert int(opts["ntasks"]) == nodes * per_node
procs = []
for node in range(nodes):
    for local in range(per_node):
        env = {**os.environ, "SLURM_LOCALID": str(local), "SLURM_NODEID": str(node),
               "SLURM_PROCID": str(node * per_node + local)}
        procs.append(subprocess.Popen([os.environ["FAKE_BASH"], "-c", args[-1]], env=env))
sys.exit(max(p.wait() for p in procs))
'''


@needs_bash
def test_slurm_launcher_with_fake_scontrol_and_srun(tmp_path, model_dir, monkeypatch):
    """The Slurm path: node list from `scontrol`, GPUs per node from torch, one `srun` that
    starts a task per GPU with the token in the exported environment."""
    script = tmp_path / "fake_srun.py"
    script.write_text(FAKE_SRUN)
    real_run, real_srun = subprocess.run, launcher.srun_command
    asked = []

    def run(argv, **kw):
        if argv[0] != "scontrol":
            return real_run(argv, **kw)
        asked.append(argv)
        return subprocess.CompletedProcess(argv, 0, "127.0.0.1\nlocalhost\n", "")

    def srun(address, nodes, gpus):
        cmd = real_srun(address, nodes, gpus)
        assert cmd[0] == "srun"
        return [sys.executable, str(script), *cmd[1:]]

    monkeypatch.setenv("SLURM_JOB_NODELIST", "node[1-2]")
    monkeypatch.setenv("FAKE_BASH", _bash())
    monkeypatch.setattr(launcher.subprocess, "run", run)
    monkeypatch.setattr(launcher, "srun_command", srun)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    cfg = _config(tmp_path, model_dir, launcher="slurm", controller_port=launcher_port())
    engine, trainer = make_cluster(cfg)
    try:
        assert asked == [["scontrol", "show", "hostnames", "node[1-2]"]]
        assert engine.world == 2 and len(engine.cluster.procs.running) == 1
        _run_steps(engine, trainer, 1)
    finally:
        engine.close()


def test_skypilot_launcher_counts_the_workers_of_the_task(tmp_path, model_dir, monkeypatch):
    """`launcher: skypilot` with the task's variables faked: one machine with 2 GPUs."""
    port = launcher_port()
    cfg = _config(tmp_path, model_dir, launcher="skypilot", controller_port=port)
    monkeypatch.delenv("SKYPILOT_NUM_NODES", raising=False)
    monkeypatch.delenv("SKYPILOT_NUM_GPUS_PER_NODE", raising=False)
    monkeypatch.setenv("TURBO_RL_TOKEN", "shared-secret")
    with pytest.raises(ValueError, match="inside a SkyPilot task, or set cluster.workers"):
        make_cluster(cfg)
    monkeypatch.setenv("SKYPILOT_NUM_NODES", "1")
    monkeypatch.setenv("SKYPILOT_NUM_GPUS_PER_NODE", "2")
    assert launcher._start(cfg, None)[1] == 2
    cfg.cluster.workers = 3  # wins over the task's count
    assert launcher._start(cfg, None)[1] == 3
    cfg.cluster.workers = None
    monkeypatch.delenv("TURBO_RL_TOKEN")
    with pytest.raises(ValueError, match="TURBO_RL_TOKEN"):
        make_cluster(cfg)
    monkeypatch.setenv("TURBO_RL_TOKEN", "shared-secret")
    workers = [subprocess.Popen(launcher.worker_command(f"127.0.0.1:{port}", i),
                                stdin=subprocess.DEVNULL) for i in range(2)]
    try:
        engine, trainer = make_cluster(cfg)
        try:
            assert engine.world == 2 and engine.cluster.procs.running == []
            _run_steps(engine, trainer, 1)
        finally:
            engine.close()
        for w in workers:
            assert w.wait(60) == 0
    finally:
        for w in workers:
            if w.poll() is None:
                w.kill()


def test_skypilot_example_task():
    path = Path(__file__).parents[1] / "examples" / "skypilot.yaml"
    text = path.read_text(encoding="utf-8")
    task = yaml.safe_load(text)
    assert task["num_nodes"] == 2
    assert task["secrets"] == {"TURBO_RL_TOKEN": None}  # required, and no value in the file
    assert "TURBO_RL_TOKEN" not in task.get("envs", {})
    assert "TURBO_RL_TOKEN=" not in task["setup"] + task["run"]


@needs_bash
def test_skypilot_example_run_is_valid_bash():
    path = Path(__file__).parents[1] / "examples" / "skypilot.yaml"
    run = yaml.safe_load(path.read_text(encoding="utf-8"))["run"]
    # bytes: a text pipe on Windows writes "\r\n", which bash rejects
    done = subprocess.run([_bash(), "-n"], input=run.encode(), capture_output=True, timeout=30)
    assert done.returncode == 0, done.stderr


def test_external_launcher_waits_for_workers_started_elsewhere(tmp_path, model_dir, monkeypatch):
    """`launcher: external`: the controller starts nothing; two workers started here, as
    Kubernetes or a cloud job would start them, connect with the shared token."""
    port = launcher_port()
    cfg = _config(tmp_path, model_dir, launcher="external", controller_port=port)
    with pytest.raises(ValueError, match="cluster.workers"):
        make_cluster(cfg)
    cfg.cluster.workers = 2
    monkeypatch.delenv("TURBO_RL_TOKEN", raising=False)
    with pytest.raises(ValueError, match="TURBO_RL_TOKEN"):
        make_cluster(cfg)
    monkeypatch.setenv("TURBO_RL_TOKEN", "shared-secret")
    env = {**os.environ, "TURBO_RL_TOKEN": "shared-secret"}
    workers = [subprocess.Popen(launcher.worker_command(f"127.0.0.1:{port}", i), env=env,
                                stdin=subprocess.DEVNULL) for i in range(2)]
    try:
        engine, trainer = make_cluster(cfg)
        try:
            assert engine.world == 2 and engine.cluster.procs.running == []
            _run_steps(engine, trainer, 1)
        finally:
            engine.close()
        for w in workers:
            assert w.wait(60) == 0  # told to stop by the controller
    finally:
        for w in workers:
            if w.poll() is None:
                w.kill()
