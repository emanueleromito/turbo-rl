"""Checkpoints: one file per step under `<run_dir>/checkpoints`, written whole or not at all."""

from __future__ import annotations

import os
from pathlib import Path

import torch


def _files(run_dir) -> list[Path]:
    return sorted((Path(run_dir) / "checkpoints").glob("step_*.pt"))


def save_checkpoint(run_dir, step: int, state: dict) -> Path:
    """Save `state`, then delete older checkpoints. The rename is atomic, so a crash at any
    point leaves a complete checkpoint behind."""
    path = Path(run_dir) / "checkpoints" / f"step_{step:08d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    for old in _files(run_dir):
        if old < path:
            old.unlink()
    return path


def load_checkpoint(run_dir) -> dict | None:
    """The newest complete checkpoint, or None. Tensors are loaded on the CPU."""
    files = _files(run_dir)
    if not files:
        return None
    # The queues hold Problem and Rollout objects; the file is the run's own, not foreign data.
    return torch.load(files[-1], map_location="cpu", weights_only=False)
