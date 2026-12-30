"""`cluster.launcher: ray` with a fake `ray` module that runs tasks in threads."""

import sys
import threading
import types

import pytest

from test_cluster import _config, _run_steps, launcher_port
from turbo_rl.cluster import launcher, ray_launcher
from turbo_rl.cluster.launcher import make_cluster
from turbo_rl.controller import check_implemented


class _Ref:
    def __init__(self):
        self.done = threading.Event()
        self.value = self.error = None


def _fake_ray(monkeypatch):
    """Put a fake `ray` in sys.modules. Returns it, with what it was asked to do."""
    ray = types.ModuleType("ray")
    ray.inits, ray.options, ray.refs, ray.cancelled = [], [], [], []

    def remote(**options):
        ray.options.append(options)

        def wrap(fn):
            def start(*args):
                ref = _Ref()

                def run():
                    try:
                        ref.value = fn(*args)
                    except Exception as e:
                        ref.error = e
                    ref.done.set()

                ray.refs.append(ref)
                threading.Thread(target=run, daemon=True).start()
                return ref

            return types.SimpleNamespace(remote=start)

        return wrap

    def wait(refs, timeout=None):
        return (refs, []) if refs[0].done.wait(timeout) else ([], refs)

    def get(ref):
        if ref.error:
            raise ref.error
        return ref.value

    def cancel(ref, force=False):
        ray.cancelled.append((ref, force))
        ref.error = RuntimeError("cancelled")
        ref.done.set()

    ray.init = lambda **kw: ray.inits.append(kw)
    ray.remote, ray.wait, ray.get, ray.cancel = remote, wait, get, cancel
    ray.util = types.SimpleNamespace(get_node_ip_address=lambda: "127.0.0.1")
    monkeypatch.setitem(sys.modules, "ray", ray)
    return ray


def test_ray_workers_train_one_step(tmp_path, model_dir, monkeypatch):
    ray = _fake_ray(monkeypatch)
    real_call, calls = ray_launcher.subprocess.call, []

    def call(argv, **kw):
        calls.append((argv, kw["env"]["TURBO_RL_TOKEN"]))
        return real_call(argv, **kw)

    monkeypatch.setattr(ray_launcher.subprocess, "call", call)
    cfg = _config(tmp_path, model_dir, launcher="ray", workers=2,
                  controller_port=launcher_port())
    engine, trainer = make_cluster(cfg)
    try:
        assert engine.world == 2
        _run_steps(engine, trainer, 1)
    finally:
        engine.close()
    assert ray.inits == [{"address": "auto", "ignore_reinit_error": True}]
    assert ray.options == [{"num_gpus": 1, "max_retries": 0}]
    assert [ref.value for ref in ray.refs] == [0, 0] and not ray.cancelled
    assert len(calls) == 2
    for argv, token in calls:
        assert argv == launcher.worker_command(f"127.0.0.1:{cfg.cluster.controller_port}", 0)
        assert token and not any(token in arg for arg in argv)


@pytest.mark.parametrize("raises", [False, True])
def test_failed_ray_task_is_a_lost_worker(tmp_path, model_dir, monkeypatch, capsys, raises):
    """One task fails while the other never ends: that one is cancelled with force."""
    ray = _fake_ray(monkeypatch)
    lock, started, release = threading.Lock(), [], threading.Event()

    def task(address, cwd, token):
        with lock:
            started.append(address)
            first = len(started) == 1
        if not first:
            release.wait(60)
            return 0
        if raises:
            raise OSError("no such directory")
        return 3

    monkeypatch.setattr(ray_launcher, "run_worker_process", task)
    monkeypatch.setattr(launcher, "STOP_TIMEOUT_S", 0.5)
    cfg = _config(tmp_path, model_dir, launcher="ray", workers=2,
                  controller_port=launcher_port(), controller_address="localhost")
    try:
        code = 1 if raises else 3
        with pytest.raises(RuntimeError, match=f"lost a worker: ray task . .*code {code}"):
            make_cluster(cfg)
        assert [force for _, force in ray.cancelled] == [True]
        assert started[0] == f"localhost:{cfg.cluster.controller_port}"
        if raises:  # the reason is printed, not only the exit code
            assert "no such directory" in capsys.readouterr().err
    finally:
        release.set()


def test_ray_needs_workers_and_the_package(tmp_path, model_dir, monkeypatch):
    _fake_ray(monkeypatch)
    cfg = _config(tmp_path, model_dir, launcher="ray")
    for start in (check_implemented, make_cluster):
        with pytest.raises(ValueError, match="cluster.workers"):
            start(cfg)
    cfg.cluster.workers = 1
    check_implemented(cfg)
    monkeypatch.setitem(sys.modules, "ray", None)  # as if it were not installed
    for start in (check_implemented, make_cluster):
        with pytest.raises(ImportError, match="pip install ray"):
            start(cfg)
