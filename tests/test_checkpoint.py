import random

import pytest
import torch

from turbo_rl.cluster import checkpoint
from turbo_rl.cluster.checkpoint import load_checkpoint, save_checkpoint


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
