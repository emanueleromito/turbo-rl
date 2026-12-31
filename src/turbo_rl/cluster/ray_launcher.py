"""Starts the workers as tasks on a running Ray cluster, one task per GPU.

Ray only starts them: each task runs `turbo-rl worker`, which connects to the controller as any
other worker does. Ray is imported when used and is not a dependency of turbo-rl.
"""

from __future__ import annotations

import os
import subprocess
import sys

from turbo_rl.cluster.launcher import worker_command


def import_ray():
    """The `ray` module, or an error that says how to get it."""
    try:
        import ray
    except ImportError as e:
        raise ImportError("cluster.launcher ray needs Ray: pip install ray") from e
    return ray


def check_ray(cfg) -> None:
    """Fail at start when `cluster.launcher: ray` cannot run."""
    if not cfg.cluster.workers or cfg.cluster.workers < 1:
        raise ValueError("cluster.launcher ray needs cluster.workers")
    import_ray()


def run_worker_process(address: str, cwd: str, token: str) -> int:
    """The Ray task: run one worker on the GPU Ray gave this task. Returns its exit code."""
    # Ray sets CUDA_VISIBLE_DEVICES to the task's GPU, so it is number 0 of those visible.
    return subprocess.call(worker_command(address, 0), cwd=cwd, stdin=subprocess.DEVNULL,
                           env={**os.environ, "TURBO_RL_TOKEN": token})


class RayTask:
    """A Ray task with the parts of a `subprocess.Popen` that `Processes` uses."""

    def __init__(self, ref) -> None:
        self.ray, self.ref = import_ray(), ref
        self.returncode: int | None = None

    def _done(self, timeout: float | None) -> bool:
        if self.returncode is None and self.ray.wait([self.ref], timeout=timeout)[0]:
            try:
                self.returncode = self.ray.get(self.ref)
            except Exception as e:  # the task raised, was cancelled, or its node was lost
                print(f"ray task {self.ref} failed: {type(e).__name__}: {e}", file=sys.stderr,
                      flush=True)
                self.returncode = 1
        return self.returncode is not None

    def poll(self) -> int | None:
        """The exit code, or None while the task is waiting or running."""
        self._done(0)
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        """Wait for the exit code; `subprocess.TimeoutExpired` after `timeout` seconds."""
        if not self._done(timeout):
            raise subprocess.TimeoutExpired("ray task", timeout)
        return self.returncode

    def kill(self) -> None:
        """Cancel the task and end the Ray process that runs it."""
        self.ray.cancel(self.ref, force=True)
