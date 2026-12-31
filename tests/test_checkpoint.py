import random
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from turbo_rl.cluster import checkpoint
from turbo_rl.cluster.checkpoint import Checkpointer, load_checkpoint, save_checkpoint
from turbo_rl.tasks.base import Problem


def test_problem_with_numpy_values_stays_loadable(tmp_path):
    text, number = np.str_("p"), np.int64(2)
    problem = Problem(text, number, text, number, text, text)
    values = asdict(problem)
    assert {k: type(v) for k, v in values.items()} == {
        "task": str, "seed": int, "language": str, "difficulty": int, "prompt": str,
        "system": str}
    save_checkpoint(tmp_path, 1, {"scheduler": {"queue": [values]}, "step": 1})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = load_checkpoint(tmp_path)
    assert Problem(**out["scheduler"]["queue"][0]) == problem


@pytest.mark.parametrize("field, value", [
    ("task", None), ("language", b"en"), ("prompt", 5), ("system", 5),
    ("seed", "1"), ("difficulty", 1.5)])
def test_problem_refuses_other_types(field, value):
    values = {"task": "t", "seed": 1, "language": "en", "difficulty": 0, "prompt": "p"}
    assert Problem(**values).system is None
    with pytest.raises(TypeError, match=f"Problem.{field} must be .*{type(value).__name__}"):
        Problem(**{**values, field: value})


def test_round_trip(tmp_path):
    model = torch.nn.Linear(3, 2)
    opt = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 3)).sum().backward()
    opt.step()
    random.seed(1)
    state = {"trainer": {"model": model.state_dict(), "opt": opt.state_dict()},
             "scheduler": {"queue": [{"task": "a", "seed": 1}], "next_gid": 4},
             "random": random.getstate(), "step": 7}
    save_checkpoint(tmp_path, 7, state)
    out = load_checkpoint(tmp_path)
    assert out["scheduler"] == state["scheduler"] and out["step"] == 7
    assert out["random"] == state["random"]
    for k, v in model.state_dict().items():
        assert torch.equal(out["trainer"]["model"][k], v)
    a, b = out["trainer"]["opt"]["state"][0], opt.state_dict()["state"][0]
    assert torch.equal(a["exp_avg"], b["exp_avg"])


def test_newest_complete_one_wins(tmp_path):
    assert load_checkpoint(tmp_path) is None
    save_checkpoint(tmp_path, 9, {"step": 9})
    save_checkpoint(tmp_path, 10, {"step": 10})
    (tmp_path / "checkpoints" / "step_00000011.pt.tmp").write_bytes(b"half written")
    assert load_checkpoint(tmp_path) == {"step": 10}


def test_crash_while_saving_keeps_the_old_one(tmp_path, monkeypatch):
    save_checkpoint(tmp_path, 1, {"step": 1})

    def crash(state, f):
        f.write(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(checkpoint.torch, "save", crash)
    with pytest.raises(KeyboardInterrupt):
        save_checkpoint(tmp_path, 2, {"step": 2})
    assert load_checkpoint(tmp_path) == {"step": 1}


def test_keep_and_fall_back_over_a_damaged_newest(tmp_path):
    for step in (1, 2, 3):
        save_checkpoint(tmp_path, step, {"step": step}, keep=2)
    names = sorted(p.name for p in (tmp_path / "checkpoints").glob("*.pt"))
    assert names == ["step_00000002.pt", "step_00000003.pt"]
    (tmp_path / "checkpoints" / "step_00000003.pt").write_bytes(b"damaged")
    with pytest.warns(UserWarning, match="step_00000003.pt"):
        assert load_checkpoint(tmp_path) == {"step": 2}


class _Touch:
    """Unpickling it in full creates the file."""

    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return Path.touch, (self.path,)


def test_a_file_with_an_object_is_skipped_and_runs_nothing(tmp_path):
    marker = tmp_path / "ran"
    save_checkpoint(tmp_path, 1, {"step": 1})
    save_checkpoint(tmp_path, 2, {"step": 2, "extra": _Touch(marker)}, keep=2)
    with pytest.warns(UserWarning, match="step_00000002.pt: it does not load"):
        assert load_checkpoint(tmp_path) == {"step": 1}
    assert not marker.exists()


def test_background_checkpointer(tmp_path):
    t = torch.ones(3)
    ckpt = Checkpointer(tmp_path, keep=1, background=True)
    ckpt.save(1, {"step": 1, "w": t})
    t += 1  # training goes on: the write holds a copy
    ckpt.save(2, {"step": 2, "w": t})
    ckpt.close()
    out = load_checkpoint(tmp_path)
    assert out["step"] == 2 and torch.equal(out["w"], torch.full((3,), 2.0))
    assert len(list((tmp_path / "checkpoints").glob("*.pt"))) == 1
    with pytest.raises(ValueError):
        Checkpointer(tmp_path, keep=0)


def test_background_write_error_is_raised(tmp_path, monkeypatch):
    def fail(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(checkpoint, "save_checkpoint", fail)
    ckpt = Checkpointer(tmp_path, background=True)
    ckpt.save(1, {"step": 1})
    with pytest.raises(OSError, match="disk full"):
        ckpt.close()
