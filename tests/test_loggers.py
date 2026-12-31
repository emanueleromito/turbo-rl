"""TensorBoard, MLflow and SwanLab loggers against fake modules."""

import importlib.machinery
import json
import sys
import types

import pytest

from turbo_rl.config import Config
from turbo_rl.loggers import MultiLogger, check_available, make_logger, mlflow_name


def _module(name):
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
    return mod


def _cfg(tmp_path, **logging):
    return Config.model_validate({"run": {"name": "r", "output_dir": str(tmp_path)},
                                  "logging": logging})


RECORD = {"step": 3, "reward_mean": 0.5, "shares_pct": {"0": {"train": 40.0}},
          "prompts": [["add", 1, "en"]]}


def test_missing_backends_fail_at_start(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "tensorboard", None)
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with pytest.raises(ModuleNotFoundError, match=r"turbo-rl\[tensorboard\]"):
        check_available(_cfg(tmp_path, tensorboard=True))
    with pytest.raises(ModuleNotFoundError, match=r"turbo-rl\[mlflow\]"):
        check_available(_cfg(tmp_path, mlflow=True))
    check_available(_cfg(tmp_path))
    assert make_logger(_cfg(tmp_path), tmp_path) is None


def test_tensorboard(tmp_path, monkeypatch):
    calls = []

    class Writer:
        def __init__(self, log_dir):
            calls.append(("init", log_dir))

        def add_scalar(self, key, value, step):
            calls.append((key, value, step))

        def close(self):
            calls.append(("close",))

    fake = _module("torch.utils.tensorboard")
    fake.SummaryWriter = Writer
    monkeypatch.setitem(sys.modules, "tensorboard", _module("tensorboard"))
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", fake)
    cfg = _cfg(tmp_path, tensorboard=True)
    check_available(cfg)
    log = make_logger(cfg, tmp_path / "r")
    log.step(RECORD)
    log.eval(4, {"held_out": 0.25})
    log.finish({"steps": 4})
    assert calls[0] == ("init", str(tmp_path / "r" / "tensorboard"))
    assert ("reward_mean", 0.5, 3) in calls and ("shares_pct/0/train", 40.0, 3) in calls
    assert ("eval/held_out", 0.25, 4) in calls and calls[-1] == ("close",)
    assert not any(c[0].startswith("prompts") for c in calls[1:-1])


def _fake_mlflow(calls):
    fake = _module("mlflow")
    fake.set_tracking_uri = lambda uri: calls.append(("uri", uri))
    fake.set_experiment = lambda name: calls.append(("experiment", name))

    def start_run(run_id=None, run_name=None):
        calls.append(("start", run_id, run_name))
        return types.SimpleNamespace(info=types.SimpleNamespace(run_id="abc123"))

    fake.start_run = start_run
    fake.log_params = lambda p: calls.append(("params", p))
    fake.log_metrics = lambda m, step=None: calls.append(("metrics", m, step))
    fake.end_run = lambda status: calls.append(("end", status))
    return fake


def test_mlflow_new_run_then_resume(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "mlflow", _fake_mlflow(calls))
    cfg = _cfg(tmp_path, mlflow=True, mlflow_tracking_uri="file:./x", mlflow_experiment="e")
    run_dir = tmp_path / "r"
    run_dir.mkdir()
    log = make_logger(cfg, run_dir)
    log.step(RECORD)
    log.eval(4, {"benchmark:x": 0.5})
    log.finish(None)  # a failed run
    assert calls[:3] == [("uri", "file:./x"), ("experiment", "e"), ("start", None, "r")]
    params = {k: v for c in calls if c[0] == "params" for k, v in c[1].items()}
    assert params["train.learning_rate"] == str(cfg.train.learning_rate)
    assert all(len(c[1]) <= 100 for c in calls if c[0] == "params")
    metrics = [c for c in calls if c[0] == "metrics"]
    assert metrics[0][1]["reward_mean"] == 0.5 and metrics[0][2] == 3
    assert metrics[1] == ("metrics", {"eval/benchmark_x": 0.5}, 4)
    assert calls[-1] == ("end", "FAILED")
    assert (run_dir / "mlflow_id.txt").read_text(encoding="utf-8") == "abc123"

    calls.clear()
    log = make_logger(cfg, run_dir)
    log.finish({"steps": 4, "note": "text"})
    assert ("start", "abc123", None) in calls and not any(c[0] == "params" for c in calls)
    assert ("metrics", {"summary/steps": 4.0}, None) in calls and calls[-1] == ("end", "FINISHED")


def _fake_swanlab(calls):
    fake = _module("swanlab")

    def init(**kwargs):
        calls.append(("init", kwargs))
        return types.SimpleNamespace(log=lambda d, step=None: calls.append(("log", d, step)))

    fake.init = init
    fake.finish = lambda: calls.append(("finish",))
    return fake


def test_swanlab_new_run_then_resume(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "swanlab", _fake_swanlab(calls))
    cfg = _cfg(tmp_path, swanlab=True, swanlab_project="p", swanlab_workspace="w",
               swanlab_mode="offline")
    check_available(cfg)
    run_dir = tmp_path / "r"
    run_dir.mkdir()
    log = make_logger(cfg, run_dir)
    log.step(RECORD)
    log.eval(4, {"held_out": 0.25})
    log.finish(None)  # a failed run
    init = calls[0][1]
    run_id = (run_dir / "swanlab_id.txt").read_text(encoding="utf-8")
    assert (init["project"], init["workspace"], init["mode"]) == ("p", "w", "offline")
    assert init["id"] == run_id and init["resume"] == "allow"
    assert init["experiment_name"] == "r" and init["config"] == cfg.model_dump()
    assert init["logdir"] == str(run_dir / "swanlab")
    assert calls[1:] == [("log", {"step": 3, "reward_mean": 0.5, "shares_pct/0/train": 40.0}, 3),
                         ("log", {"eval/held_out": 0.25}, 4), ("finish",)]

    calls.clear()
    log = make_logger(cfg, run_dir)
    log.finish({"steps": 4, "note": "text"})  # no step seen
    assert calls[0][1]["id"] == run_id
    assert calls[1:] == [("log", {"summary/steps": 4}, None), ("finish",)]

    calls.clear()
    log = make_logger(cfg, run_dir)
    log.eval(5, {"held_out": 0.5})
    log.finish({"steps": 5})
    assert calls[-2:] == [("log", {"summary/steps": 5}, 5), ("finish",)]


def test_swanlab_missing_or_off(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "swanlab", None)  # any import of it would raise
    with pytest.raises(ModuleNotFoundError, match="pip install swanlab"):
        check_available(_cfg(tmp_path, swanlab=True))
    check_available(_cfg(tmp_path))
    assert make_logger(_cfg(tmp_path), tmp_path) is None


def test_mlflow_name():
    assert mlflow_name("eval/held_out") == "eval/held_out"
    assert mlflow_name("eval/bench:x@y") == "eval/bench_x_y"


def test_multi_logger_sends_each_step_once(tmp_path):
    sent = []

    class Fake:
        def step(self, record):
            sent.append(("step", record["step"]))

        def eval(self, step, means):
            sent.append(("eval", step))

    def send(log, *steps):
        sent.clear()
        for n in steps:
            if n:
                log.step({"step": n})
            log.eval(n, {})
        return list(sent)

    path = tmp_path / "new" / "logged_steps.json"
    both = [("eval", 0), ("step", 1), ("eval", 1)]
    assert send(MultiLogger([Fake()], path), 0, 1, 1, 0) == both
    assert json.loads(path.read_text(encoding="utf-8")) == {"step": 1, "eval": 1}
    assert send(MultiLogger([Fake()], path), 0, 1, 2) == [("step", 2), ("eval", 2)]
    for bad in ("{", "[]", '{"step": 9}', '{"step": null, "eval": 9}'):
        path.write_text(bad, encoding="utf-8")
        assert send(MultiLogger([Fake()], path), 0, 1) == both
    assert send(MultiLogger([Fake()]), 0, 1, 1) == both  # in memory only


def test_multi_logger_finishes_all_then_raises():
    done = []

    class Bad:
        def finish(self, summary=None):
            raise RuntimeError("bad")

    class Good:
        def finish(self, summary=None):
            done.append(summary)

    with pytest.raises(RuntimeError, match="bad"):
        MultiLogger([Bad(), Good()]).finish({"a": 1})
    assert done == [{"a": 1}]
