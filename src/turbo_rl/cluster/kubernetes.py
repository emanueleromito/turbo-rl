"""Starts the workers as a Kubernetes Job, one pod per GPU, with the installed `kubectl`."""

from __future__ import annotations

import copy
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import yaml

POLL_S = 10.0  # between two reads of the Job's status
_ERRORS = (OSError, RuntimeError, ValueError, subprocess.SubprocessError)


def check_kubernetes(cfg) -> dict:
    """The pod in `cluster.pod_template`, or an error when this launcher cannot run."""
    c = cfg.cluster
    if not c.workers or c.workers < 1 or not c.pod_template:
        raise ValueError("cluster.launcher kubernetes needs cluster.workers, cluster.pod_template")
    if not shutil.which("kubectl"):
        raise ValueError("cluster.launcher kubernetes needs the kubectl command on the PATH")
    try:
        pod = yaml.safe_load(Path(c.pod_template).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as e:
        raise ValueError(f"cannot read cluster.pod_template {c.pod_template}: {e}") from e
    spec = pod.get("spec") if isinstance(pod, dict) else None
    if not (isinstance(spec, dict) and pod.get("kind") == "Pod" and spec.get("containers")):
        raise ValueError(f"cluster.pod_template {c.pod_template} must be a `kind: Pod` with a "
                         "container")
    return pod


def job_name(run_name: str) -> str:
    """A new name for the Job and the Secret: the run name as a DNS label, and 6 random digits."""
    label = re.sub(r"[^a-z0-9]+", "-", run_name.lower()).strip("-")[:40].rstrip("-")
    return f"{label or 'turbo-rl'}-{secrets.token_hex(3)}"


def manifests(template: dict, name: str, workers: int, address: str, token: str) -> list[dict]:
    """The Secret with the run token and the Job whose pods are made from `template`."""
    pod = copy.deepcopy(template)
    pod_meta, spec = pod.get("metadata") or {}, pod["spec"]
    meta = {"name": name, "labels": {"app": "turbo-rl"}}
    if "namespace" in pod_meta:
        meta["namespace"] = pod_meta.pop("namespace")

    spec["restartPolicy"] = "Never"
    worker = spec["containers"][0]
    worker["command"] = ["turbo-rl", "worker", "--controller", address, "--gpu", "0"]
    worker.pop("args", None)  # they would be appended to the command
    worker.setdefault("workingDir", os.getcwd())
    env = [e for e in worker.get("env") or [] if e["name"] != "TURBO_RL_TOKEN"]
    ref = {"secretKeyRef": {"name": name, "key": "TURBO_RL_TOKEN"}}
    worker["env"] = [*env, {"name": "TURBO_RL_TOKEN", "valueFrom": ref}]
    resources = worker["resources"] = worker.get("resources") or {}
    limits = resources["limits"] = resources.get("limits") or {}
    limits.setdefault("nvidia.com/gpu",
                      (resources.get("requests") or {}).get("nvidia.com/gpu", "1"))

    secret = {"apiVersion": "v1", "kind": "Secret", "metadata": meta,
              "stringData": {"TURBO_RL_TOKEN": token}}
    job = {"apiVersion": "batch/v1", "kind": "Job", "metadata": copy.deepcopy(meta),
           "spec": {"parallelism": workers, "completions": workers, "backoffLimit": 0,
                    "ttlSecondsAfterFinished": 3600,  # then Kubernetes removes it
                    "template": {"metadata": pod_meta, "spec": spec}}}
    return [secret, job]


def _kubectl(args: list[str], stdin: str | None = None) -> str:
    """Run kubectl and return what it printed."""
    out = subprocess.run(["kubectl", *args], input=stdin or "", capture_output=True,
                         encoding="utf-8", errors="replace", timeout=30)
    if out.returncode:
        raise RuntimeError(f"kubectl {args[0]} failed: {out.stderr.strip()}")
    return out.stdout


class KubernetesJob:
    """Creates the objects from `manifests` and has the parts of a `subprocess.Popen` that
    `Processes` uses. Nothing is left in the cluster when creating fails."""

    def __init__(self, items: list[dict]) -> None:
        meta = items[-1]["metadata"]
        self.name, self.workers = meta["name"], items[-1]["spec"]["completions"]
        self._in = ["--namespace", meta["namespace"]] if "namespace" in meta else []
        self.returncode: int | None = None
        self._ended, self._deleted = threading.Event(), False
        try:
            # stdin keeps the token out of the command line; `apply` would annotate the Secret
            _kubectl(["create", "-f", "-"],
                     json.dumps({"apiVersion": "v1", "kind": "List", "items": items}))
        except BaseException:
            self.kill()
            raise
        # its own thread: kubectl can take long, and poll() must never block
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self) -> None:
        while not self._ended.is_set():
            try:
                out = _kubectl(["get", "job", self.name, "-o", "json", *self._in])
                status = json.loads(out).get("status", {})
            except _ERRORS:
                status = {}  # tried again; the hub's heartbeats also see lost workers
            if status.get("failed", 0) > 0:
                self._end(1)
            elif status.get("succeeded", 0) >= self.workers:
                self._end(0)
            self._ended.wait(POLL_S)

    def _end(self, code: int) -> None:
        if not self._ended.is_set():
            self.returncode = code
            self._ended.set()

    def poll(self) -> int | None:
        """0 when every pod succeeded, 1 when one failed, else None. Never blocks."""
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        """Wait for the end and delete the Job, also when `timeout` seconds pass first."""
        ended = self._ended.wait(timeout)
        self.kill()
        if not ended:
            raise subprocess.TimeoutExpired("kubernetes job", timeout)
        return self.returncode

    def kill(self) -> None:
        """Delete the Job and the Secret, once; Kubernetes then ends the pods."""
        self._end(-9)
        if self._deleted:
            return
        self._deleted = True
        args = ["delete", "job,secret", self.name, "--ignore-not-found", "--wait=false", *self._in]
        try:
            _kubectl(args)
        except _ERRORS as e:  # the run goes on
            print(f"turbo-rl: {e}\nturbo-rl: delete it yourself: kubectl {' '.join(args)}",
                  file=sys.stderr, flush=True)
