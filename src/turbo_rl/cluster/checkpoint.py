"""Checkpoints: one file per step under `<run_dir>/checkpoints`, written whole or not at all.

A checkpoint is a dict of named states (`trainer`, `scheduler`, `sampler`, ...). A loader takes
the names it knows and skips the others, so a new part of the run can add its own state without
breaking older files.

A file is read as data and cannot run code, so a component's `state_dict` must hold only plain
data (dicts, lists, tuples, numbers, text) and tensors.
"""

from __future__ import annotations

import os
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import torch


def _files(run_dir) -> list[Path]:
    return sorted((Path(run_dir) / "checkpoints").glob("step_*.pt"))


def save_checkpoint(run_dir, step: int, state: dict, keep: int = 1) -> Path:
    """Save `state`, then delete all but the `keep` newest checkpoints. The rename is atomic, so
    a crash at any point leaves a complete checkpoint behind."""
    path = Path(run_dir) / "checkpoints" / f"step_{step:08d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    older = [f for f in _files(run_dir) if f < path]
    for old in older[: max(len(older) - (keep - 1), 0)]:
        old.unlink()
    return path


def load_checkpoint(run_dir) -> dict | None:
    """The newest checkpoint that loads, or None. A file that does not load (damaged on disk, or
    holding other objects) is skipped with a warning. Tensors are loaded on the CPU."""
    for path in reversed(_files(run_dir)):
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            warnings.warn(f"skipping checkpoint {path.name}: it does not load ({exc})")
            continue
        if isinstance(state, dict) and "step" in state:
            return state
        warnings.warn(f"skipping checkpoint {path.name}: no step in it")
    return None


def cpu_copy(state):
    """A copy of `state` whose tensors are new CPU tensors, so training can go on meanwhile."""
    if isinstance(state, torch.Tensor):
        return state.detach().to("cpu", copy=True)
    if isinstance(state, dict):
        return {k: cpu_copy(v) for k, v in state.items()}
    if isinstance(state, (list, tuple)):
        return type(state)(cpu_copy(v) for v in state)
    return state


class Checkpointer:
    """Writes checkpoints in order. With `background`, the state is copied to the CPU and
    written in a thread; the next save and `close` wait for the write before. With `remote`
    (a `RemoteRun`), each file is then uploaded; a failed upload only warns."""

    def __init__(self, run_dir, keep: int = 1, background: bool = False, remote=None) -> None:
        if keep < 1:
            raise ValueError("cluster.keep_checkpoints must be >= 1")
        self.run_dir, self.keep, self.remote = Path(run_dir), keep, remote
        self._pool = ThreadPoolExecutor(1, "checkpoint") if background else None
        self._pending: Future | None = None

    def save(self, step: int, state: dict) -> None:
        """Write a checkpoint of this step, in the background if so configured."""
        self.wait()
        if self._pool is None:
            self._write(step, state)
            return
        self._pending = self._pool.submit(self._write, step, cpu_copy(state))

    def _write(self, step: int, state: dict) -> None:
        path = save_checkpoint(self.run_dir, step, state, self.keep)
        if self.remote is None:
            return
        try:
            self.remote.upload(self.run_dir, path)
        except Exception as exc:  # the local file exists; the next checkpoint tries again
            warnings.warn(f"could not copy {path.name} to {self.remote.url}: "
                          f"{type(exc).__name__}: {exc}")

    def wait(self) -> None:
        """Wait for the write in flight; raise its error."""
        pending, self._pending = self._pending, None
        if pending is not None:
            pending.result()

    def close(self) -> None:
        """Wait for a write in progress and stop the background thread."""
        try:
            self.wait()
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=True)
