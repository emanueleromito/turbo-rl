"""Control API: the HTTP endpoint on its own, the CLI, and a run stopped and resumed through it."""

import json
import threading
import time
import urllib.error
import urllib.request

import pytest
import torch
from typer.testing import CliRunner

from test_controller import _config, _edit, _lines, _weights
from turbo_rl.cli import app
from turbo_rl.config import Config
from turbo_rl.control import ADDRESS_FILE, Control, request

runner = CliRunner()
TOKEN = "test-token"


@pytest.fixture
def control(tmp_path, monkeypatch):
    monkeypatch.setenv("TURBO_RL_TOKEN", TOKEN)
    c = Control(Config(), tmp_path)
    yield c
    c.close()


def test_needs_a_token(tmp_path, monkeypatch):
    monkeypatch.delenv("TURBO_RL_TOKEN", raising=False)
    with pytest.raises(ValueError, match="TURBO_RL_TOKEN"):
        Control(Config(), tmp_path)


def test_binds_to_localhost_and_checks_the_token(control, tmp_path):
    addr = json.loads((tmp_path / ADDRESS_FILE).read_text(encoding="utf-8"))
    assert addr["host"] == "127.0.0.1" and addr["port"] > 0 and TOKEN not in json.dumps(addr)
    for headers in ({}, {"Authorization": "Bearer wrong"}):
        req = urllib.request.Request(f"http://127.0.0.1:{addr['port']}/pause", data=b"{}",
                                     method="POST", headers=headers)
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=10)
        assert e.value.code == 401
    assert not control.paused


def test_commands(control, tmp_path):
    assert request(tmp_path, "status")[1]["paused"] is False
    assert request(tmp_path, "pause")[0] == 200 and control.paused
    assert request(tmp_path, "resume")[0] == 200 and not control.paused
    assert request(tmp_path, "checkpoint")[0] == 200
    assert control.take_checkpoint() and not control.take_checkpoint()
    assert request(tmp_path, "set", {"model.name": "x"})[0] == 400
    assert request(tmp_path, "set", {"eval.every_steps": 0})[0] == 400
    assert request(tmp_path, "set", {"eval.every_steps": True})[0] == 400
    assert request(tmp_path, "set", {})[0] == 400
    assert request(tmp_path, "bogus")[0] == 404
    status, reply = request(tmp_path, "set", {"train.learning_rate": 1e-4, "run.steps": 9})
    assert status == 200 and reply["pending_sets"] == {"train.learning_rate": 1e-4,
                                                       "run.steps": 9}
    assert control.take_sets() == {"train.learning_rate": 1e-4, "run.steps": 9}
    assert control.take_sets() == {}
    assert request(tmp_path, "stop")[0] == 200 and control.stop
    control.close()
    assert not (tmp_path / ADDRESS_FILE).exists()
    with pytest.raises(FileNotFoundError):
        request(tmp_path, "status")
    control.close = lambda: None  # closed already


def test_ctl_cli(control, tmp_path):
    res = runner.invoke(app, ["ctl", str(tmp_path), "set", "eval.every_steps=3",
                              "train.learning_rate=2e-4"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["pending_sets"] == {"eval.every_steps": 3,
                                                      "train.learning_rate": 2e-4}
    assert runner.invoke(app, ["ctl", str(tmp_path), "set", "run.name=x"]).exit_code == 1
    assert runner.invoke(app, ["ctl", str(tmp_path), "set"]).exit_code == 2
    assert runner.invoke(app, ["ctl", str(tmp_path), "pause", "x"]).exit_code == 2
    assert runner.invoke(app, ["ctl", str(tmp_path), "pause"]).exit_code == 0 and control.paused
    assert runner.invoke(app, ["ctl", str(tmp_path / "none"), "status"]).exit_code == 1


def test_stop_then_resume_equals_uninterrupted(tmp_path, model_dir, monkeypatch):
    """N steps straight vs N/2 steps, stop through the API, resume, N/2 more: same problems,
    same weights."""
    from turbo_rl import controller

    monkeypatch.setenv("TURBO_RL_TOKEN", TOKEN)
    base = _config(tmp_path, model_dir)
    keys = {"run": {"steps": 4}, "tasks": {"selector": "adaptive"},
            "cluster": {"checkpoint_every_steps": 3}}

    def score(pool, guards, group):
        for r in group:
            r.reward = float(r.token_ids[0] % 2)

    monkeypatch.setattr(controller, "score_group", score)
    whole = _edit(base, "whole", **keys)
    cut = _edit(base, "cut", control={"enabled": True}, **keys)
    assert runner.invoke(app, ["train", str(whole)], catch_exceptions=False).exit_code == 0
    runs = tmp_path / "runs"

    run_step = controller.StrictScheduler.run_step

    async def stop_at_2(self, step, rec):
        if step == 2:  # the command arrives during step 2 and acts after it
            assert request(runs / "cut", "stop")[0] == 200
        return await run_step(self, step, rec)

    monkeypatch.setattr(controller.StrictScheduler, "run_step", stop_at_2)
    assert runner.invoke(app, ["train", str(cut)], catch_exceptions=False).exit_code == 0
    monkeypatch.setattr(controller.StrictScheduler, "run_step", run_step)
    assert [s["step"] for s in _lines(runs / "cut" / "steps.jsonl")] == [1, 2]
    assert [p.name for p in (runs / "cut" / "checkpoints").glob("*.pt")] == ["step_00000002.pt"]
    assert not (runs / "cut" / "final").exists() and not (runs / "cut" / ADDRESS_FILE).exists()
    assert [c["command"] for c in _lines(runs / "cut" / "control.jsonl")] == ["stop"]
    summary = json.loads((runs / "cut" / "summary.json").read_text(encoding="utf-8"))
    assert summary["stopped_at_step"] == 2

    res = runner.invoke(app, ["train", str(cut), "--resume", str(runs / "cut")],
                        catch_exceptions=False)
    assert res.exit_code == 0
    same = ("prompts", "reward_mean", "loss", "weight_version")
    after, ref = _lines(runs / "cut" / "steps.jsonl"), _lines(runs / "whole" / "steps.jsonl")
    assert [s["step"] for s in after] == [1, 2, 3, 4]
    assert [[s[k] for k in same] for s in after] == [[s[k] for k in same] for s in ref]
    a, b = _weights(runs / "whole"), _weights(runs / "cut")
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert _lines(runs / "whole" / "eval.jsonl") == _lines(runs / "cut" / "eval.jsonl")


def test_set_learning_rate_is_kept_across_a_restart(tmp_path, model_dir, monkeypatch):
    from turbo_rl import controller
    from turbo_rl.cluster.transport import WorkerLost

    monkeypatch.setenv("TURBO_RL_TOKEN", TOKEN)
    path = _edit(_config(tmp_path, model_dir), "lost", run={"steps": 4, "save_final": False},
                 cluster={"checkpoint_every_steps": 2, "max_restarts": 1},
                 control={"enabled": True})
    run = tmp_path / "runs" / "lost"
    run_step, lost = controller.StrictScheduler.run_step, []

    async def set_then_die(self, step, rec):
        if step == 3 and not lost:  # after the checkpoint of step 2; acts after step 3
            assert request(run, "set", {"train.learning_rate": 5e-4})[0] == 200
        if step == 4 and not lost:  # before the next checkpoint
            lost.append(step)
            raise WorkerLost("lost a worker: simulated")
        return await run_step(self, step, rec)

    monkeypatch.setattr(controller.StrictScheduler, "run_step", set_then_die)
    with pytest.warns(UserWarning, match="restart 1 of 1, from step 2"):
        assert runner.invoke(app, ["train", str(path)], catch_exceptions=False).exit_code == 0
    steps = _lines(run / "steps.jsonl")
    assert [s["step"] for s in steps] == [1, 2, 3, 4]
    assert [s["lr"] for s in steps[2:]] == pytest.approx([5e-4] * 2)  # both run after the restart


def test_pause_set_and_resume_during_a_run(tmp_path, model_dir, monkeypatch):
    from turbo_rl import controller

    monkeypatch.setenv("TURBO_RL_TOKEN", TOKEN)
    path = _edit(_config(tmp_path, model_dir), "live", run={"steps": 4, "save_final": False},
                 control={"enabled": True})
    run = tmp_path / "runs" / "live"
    seen = []
    run_step = controller.StrictScheduler.run_step

    def resume_later():  # once the loop holds after step 1
        while not seen or seen[-1]["step"] < 1:
            time.sleep(0.05)
            seen.append(request(run, "status")[1])
        request(run, "resume")

    async def live(self, step, rec):
        if step == 1:
            request(run, "pause")
            request(run, "set", {"eval.every_steps": 1, "train.learning_rate": 5e-4})
            threading.Thread(target=resume_later, daemon=True).start()
        return await run_step(self, step, rec)

    monkeypatch.setattr(controller.StrictScheduler, "run_step", live)
    assert runner.invoke(app, ["train", str(path)], catch_exceptions=False).exit_code == 0
    assert seen[-1]["paused"] and seen[-1]["step"] == 1
    assert seen[-1]["overrides"] == {"eval.every_steps": 1, "train.learning_rate": 5e-4}
    log = _lines(run / "control.jsonl")
    assert [c["command"] for c in log] == ["set", "pause", "resume"]
    assert sorted({r["step"] for r in _lines(run / "eval.jsonl")}) == [2, 3, 4]
    steps = _lines(run / "steps.jsonl")
    assert [s["lr"] for s in steps[1:]] == pytest.approx([5e-4] * 3)  # step 1 is the warmup
