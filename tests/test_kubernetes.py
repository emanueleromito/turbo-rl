"""`cluster.launcher: kubernetes` with a fake `kubectl` that runs the pods as local processes."""

import copy
import json
import os
import re
import shutil
import subprocess
import sys
import threading

import pytest

from test_cluster import _config, _run_steps, launcher_port
from turbo_rl.cluster import kubernetes
from turbo_rl.cluster.launcher import make_cluster
from turbo_rl.controller import check_implemented

POD = {"kind": "Pod", "metadata": {"name": "mine", "namespace": "ns"},
       "spec": {"containers": [{"name": "worker", "image": "img"}]}}


class _Kubectl:
    """Stands in for `_kubectl`: `create` starts the container command, once per pod."""

    def __init__(self, failure=None):
        self.failure, self.calls, self.pods, self.gets = failure, [], [], 0

    def __call__(self, args, stdin=None):
        self.calls.append((args, stdin))
        if args[0] == "create":
            if self.failure == "create":
                raise RuntimeError("kubectl create failed: forbidden")
            secret, job = json.loads(stdin)["items"]
            worker = job["spec"]["template"]["spec"]["containers"][0]
            argv = [sys.executable, "-m", "turbo_rl.cli", *worker["command"][1:]]
            env = {**os.environ, **secret["stringData"]}
            for _ in range(0 if self.failure else job["spec"]["parallelism"]):
                self.pods.append(subprocess.Popen(argv, env=env, cwd=worker["workingDir"]))
        elif args[0] == "get":
            self.gets += 1
            if self.gets % 2:  # every other read fails
                raise subprocess.TimeoutExpired("kubectl", 30)
            codes = [p.poll() for p in self.pods]
            failed = 1 if self.failure else sum(c not in (None, 0) for c in codes)
            return json.dumps({"status": {"succeeded": codes.count(0), "failed": failed}})
        return ""


def _setup(tmp_path, model_dir, monkeypatch, fake):
    (tmp_path / "pod.yaml").write_text(json.dumps(POD))  # JSON is YAML
    monkeypatch.setattr(kubernetes, "_kubectl", fake)
    monkeypatch.setattr(kubernetes, "POLL_S", 0.2)
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: name)  # kubectl is "there"
    return _config(tmp_path, model_dir, launcher="kubernetes", workers=2,
                   pod_template=str(tmp_path / "pod.yaml"), controller_address="127.0.0.1",
                   controller_port=launcher_port())


def _assert_deleted(fake):
    name = json.loads(fake.calls[0][1])["items"][1]["metadata"]["name"]
    assert [args for args, _ in fake.calls if args[0] == "delete"] == [
        ["delete", "job,secret", name, "--ignore-not-found", "--wait=false", "--namespace", "ns"]]


def test_manifests_keep_the_template_and_hide_the_token():
    template = copy.deepcopy(POD)
    template["spec"].update(nodeSelector={"gpu": "yes"}, volumes=[{"name": "v"}])
    template["spec"]["containers"].append({"name": "extra", "image": "other"})
    before = copy.deepcopy(template)
    secret, job = kubernetes.manifests(template, "run-abc123", 3, "10.0.0.1:5555", "s3cret")
    assert template == before
    assert secret["stringData"] == {"TURBO_RL_TOKEN": "s3cret"}
    assert "s3cret" not in json.dumps(job)
    pod = job["spec"]["template"]["spec"]
    assert pod["nodeSelector"] == {"gpu": "yes"} and pod["volumes"] == [{"name": "v"}]
    assert pod["containers"][1] == {"name": "extra", "image": "other"}
    assert pod["containers"][0]["resources"]["limits"] == {"nvidia.com/gpu": "1"}

    template["spec"]["containers"][0]["resources"] = {"limits": {"nvidia.com/gpu": "2"}}
    assert "'nvidia.com/gpu': '2'" in str(kubernetes.manifests(template, "n", 1, "h:1", "t"))


@pytest.mark.parametrize("run_name", ["x" * 100, "My_Run.v2 (final)", "__", "a" * 39 + "-b"])
def test_job_names_are_dns_labels(run_name):
    name = kubernetes.job_name(run_name)
    assert re.fullmatch(r"[a-z0-9]([a-z0-9-]{0,45}[a-z0-9])?", name) and "--" not in name


def test_kubernetes_workers_train_one_step(tmp_path, model_dir, monkeypatch):
    fake = _Kubectl()
    engine, trainer = make_cluster(_setup(tmp_path, model_dir, monkeypatch, fake))
    try:
        assert engine.world == 2
        _run_steps(engine, trainer, 1)
    finally:
        engine.close()
    assert [p.wait(30) for p in fake.pods] == [0, 0]
    _assert_deleted(fake)


@pytest.mark.parametrize("failure, match", [("pod", "lost a worker: kubernetes job"),
                                            ("create", "forbidden")])
def test_failed_start_deletes_the_job(tmp_path, model_dir, monkeypatch, failure, match):
    fake = _Kubectl(failure)
    with pytest.raises(RuntimeError, match=match):
        make_cluster(_setup(tmp_path, model_dir, monkeypatch, fake))
    _assert_deleted(fake)


def test_hanging_kubectl_blocks_neither_poll_nor_the_end(monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(kubernetes, "_kubectl",
                        lambda args, stdin=None: args[0] == "get" and release.wait(60) and "")
    job = kubernetes.KubernetesJob(kubernetes.manifests(POD, "n", 1, "h:1", "t"))
    try:
        assert job.poll() is None
        with pytest.raises(subprocess.TimeoutExpired):
            job.wait(0.1)
        assert job.wait() == job.poll() == -9
    finally:
        release.set()


def test_kubernetes_needs_kubectl_workers_and_a_template(tmp_path, model_dir, monkeypatch):
    cfg = _setup(tmp_path, model_dir, monkeypatch, _Kubectl())

    def fails(match):
        with pytest.raises(ValueError, match=match):
            check_implemented(cfg)

    cfg.cluster.workers = None
    fails("cluster.workers")
    cfg.cluster.workers, cfg.cluster.pod_template = 1, None
    fails("cluster.pod_template")
    cfg.cluster.pod_template = str(tmp_path / "missing.yaml")
    fails("cannot read cluster.pod_template")
    cfg.cluster.pod_template = str(tmp_path / "pod.yaml")
    monkeypatch.setattr(shutil, "which", lambda *a, **k: None)
    fails("kubectl")
