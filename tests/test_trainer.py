import contextlib
import copy

import pytest
import torch
import torch.multiprocessing as mp

from conftest import make_model, make_tokenizer
from turbo_rl.config import Config
from turbo_rl.engine.base import Rollout
from turbo_rl.tasks.base import Problem
from turbo_rl.trainer.ddp import Trainer


def _trainer(tokenizer, lora=False, **train):
    cfg = Config.model_validate({
        "model": {"lora": {"enabled": lora, "rank": 4, "alpha": 8}},
        "train": {"learning_rate": 1e-3, "micro_batch": 2, **train}})
    return Trainer(cfg, tokenizer, make_model(tokenizer))


def _batch():
    """Rollouts of different lengths: one out of the loss, one with zero advantage."""
    rollouts = [Rollout(Problem("t", i // 3, "en", 0, f"{i // 3}+1=?"), i // 3,
                        [5 + i + k for k in range(2 + i)], [-3.0] * (2 + i), "", 0, "stop",
                        in_loss=i != 4) for i in range(6)]
    return rollouts, [1.0, -0.5, 0.0, 0.7, 2.0, -1.2]


def _weights(trainer):
    return {n: t.clone() for n, t in trainer.weights()}


def _assert_same(a, b, atol):
    assert a.keys() == b.keys()
    for n in a:
        torch.testing.assert_close(a[n], b[n], rtol=0, atol=atol)


@pytest.mark.parametrize("lora", [False, True])
def test_accumulated_step_equals_one_step(tokenizer, lora, monkeypatch):
    """In float32: under bf16 the padding of a micro-batch changes the rounding, and Adam's first
    step turns rounding noise in a near-zero gradient into a full-size weight change."""
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: contextlib.nullcontext())
    rollouts, adv = _batch()
    one, many = _trainer(tokenizer, lora), _trainer(tokenizer, lora)
    start = _weights(one)
    a = one.step(rollouts, adv)
    many.accumulate(rollouts[:2], adv[:2])
    many.accumulate([], [])
    many.accumulate(rollouts[2:5], adv[2:5])
    many.accumulate(rollouts[5:], adv[5:])
    b = many.finish_step()
    assert a["trained_tokens"] == sum(len(r.token_ids) for r in rollouts if r.in_loss)
    assert a["forwarded_rollouts"] == 4 and one.version == many.version == 1
    assert b == pytest.approx(a, abs=1e-3)
    _assert_same(_weights(one), _weights(many), 1e-5)
    assert any(not torch.equal(start[n], t) for n, t in one.weights())


def test_micro_batches_are_sorted_by_length(tokenizer, monkeypatch):
    """Less padding, same step: the order the answers arrive in does not matter."""
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: contextlib.nullcontext())
    from turbo_rl.trainer import ddp

    seen, collate = [], ddp.collate

    def spy(tok, rollouts, *a, **kw):
        seen.append([len(r.token_ids) for r in rollouts])
        return collate(tok, rollouts, *a, **kw)

    rollouts, adv = _batch()
    one, two = _trainer(tokenizer), _trainer(tokenizer)
    one.step(rollouts, adv)
    monkeypatch.setattr(ddp, "collate", spy)
    two.step(rollouts[::-1], adv[::-1])
    flat = [n for micro in seen for n in micro]
    assert len(seen) > 1 and flat == sorted(flat) and len(set(flat)) > 1
    _assert_same(_weights(one), _weights(two), 1e-5)


def _fp16_trainer(tokenizer, **train):
    cfg = Config.model_validate({"model": {"dtype": "fp16"},
                                 "train": {"learning_rate": 1e-3, "micro_batch": 2, **train}})
    return Trainer(cfg, tokenizer, make_model(tokenizer))


def test_fp16_scale_leaves_the_gradient(tokenizer):
    """The scaled fp16 step reports the gradient norm of the unscaled float32 one."""
    half = _fp16_trainer(tokenizer)
    assert half.loss_scale > 1
    a = half.step(*_batch())
    with pytest.MonkeyPatch.context() as mp_:
        mp_.setattr(torch, "autocast", lambda *a, **kw: contextlib.nullcontext())
        b = _trainer(tokenizer).step(*_batch())
    assert a["grad_norm"] == pytest.approx(b["grad_norm"], rel=0.02)
    assert not a["skipped_step"]


def test_fp16_overflow_skips_the_step_and_recovers(tokenizer):
    t = _fp16_trainer(tokenizer)
    before = _weights(t)
    t.loss_scale = 2.0 ** 40
    out = t.step(*_batch())
    assert out["skipped_step"] and out["grad_norm"] is None
    assert t.loss_scale == 2.0 ** 39 and t.version == 1 and not t.opt.state
    _assert_same(before, _weights(t), 0)
    other = _fp16_trainer(tokenizer)
    other.load_state_dict(t.state_dict())
    assert other.loss_scale == t.loss_scale
    t.loss_scale = 16.0
    assert not t.step(*_batch())["skipped_step"]
    assert any(not torch.equal(before[n], w) for n, w in t.weights())


def test_non_finite_loss_stops(tokenizer):
    t = _fp16_trainer(tokenizer)
    with torch.no_grad():
        next(t.model.parameters()).fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        t.step(*_batch())


def test_step_without_signal_keeps_the_weights(tokenizer):
    rollouts, _ = _batch()
    t = _trainer(tokenizer)
    t.step(*_batch())  # so that Adam has momentum
    before = _weights(t)
    out = t.step(rollouts, [0.0] * 6)
    _assert_same(before, _weights(t), 0)
    assert out["forwarded_rollouts"] == 0 and out["agreement_gap"] is not None
    assert t.finish_step()["agreement_gap"] is None and t.version == 3


@pytest.mark.parametrize("lora", [False, True])
def test_state_round_trip(tokenizer, lora, tmp_path):
    a, b = (_trainer(tokenizer, lora, warmup_steps=5) for _ in range(2))
    a.step(*_batch())
    a.step(*_batch())
    torch.save(a.state_dict(), tmp_path / "s.pt")
    state = torch.load(tmp_path / "s.pt", weights_only=False)
    assert all(("lora_" in n) == lora for n in state["weights"])
    b.accumulate(*_batch())  # forgotten by the load
    b.load_state_dict(state)
    assert b.version == 2
    assert a.step(*_batch()) == b.step(*_batch())
    _assert_same(_weights(a), _weights(b), 0)


def _capture_grads(trainer):
    """Gradients as they are just before clipping and the optimizer step."""
    seen = {}
    clip = torch.nn.utils.clip_grad_norm_

    def spy(params, *a, **kw):
        seen.update({n: p.grad.clone() for n, p in trainer.model.named_parameters()
                     if p.grad is not None})
        return clip(params, *a, **kw)

    torch.nn.utils.clip_grad_norm_ = spy
    return seen, lambda: setattr(torch.nn.utils, "clip_grad_norm_", clip)


def _run(rank, split, lora):
    """Two steps on this rank's share: one batch, then one without any signal."""
    trainer = _trainer(make_tokenizer(), lora)
    rollouts, adv = _batch()
    mine = [i for i in range(6) if rank is None or split[i] == rank]
    grads, restore = _capture_grads(trainer)
    out = trainer.step([rollouts[i] for i in mine], [adv[i] for i in mine])
    restore()
    trainer.step([rollouts[i] for i in mine], [0.0] * len(mine))
    return {"out": out, "grads": copy.deepcopy(grads), "weights": _weights(trainer)}


def _worker(rank, init, split, lora, path):
    torch.distributed.init_process_group("gloo", init_method=init, rank=rank, world_size=2)
    torch.manual_seed(100 + rank)  # the adapter must not depend on the process's seed
    torch.save(_run(rank, split, lora), f"{path}/{rank}.pt")
    torch.distributed.destroy_process_group()


@pytest.mark.parametrize("split, lora", [([0, 0, 0, 1, 1, 1], False), ([0] * 6, False),
                                         ([0, 0, 0, 1, 1, 1], True)])
def test_two_ranks_equal_one_process(split, lora, tmp_path):
    init = (tmp_path / "init").as_uri()
    mp.spawn(_worker, args=(init, split, lora, str(tmp_path)), nprocs=2)
    single = _run(None, split, lora)
    for rank in range(2):
        got = torch.load(tmp_path / f"{rank}.pt")
        _assert_same(got["grads"], single["grads"], 1e-4)
        _assert_same(got["weights"], single["weights"], 1e-4)
        assert got["out"] == pytest.approx(single["out"], abs=1e-3)


@pytest.mark.parametrize("lora", [False, True])
def test_train_zero_advantage_changes_work_not_weights(tokenizer, lora, monkeypatch):
    """Forwarding zero-advantage answers costs a forward and backward but adds a zero gradient."""
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: contextlib.nullcontext())
    rollouts, adv = _batch()
    skip = _trainer(tokenizer, lora)
    keep = _trainer(tokenizer, lora, train_zero_advantage=True)
    a, b = skip.step(rollouts, adv), keep.step(rollouts, adv)
    assert (a["forwarded_rollouts"], b["forwarded_rollouts"]) == (4, 5)
    assert a["trained_tokens"] == b["trained_tokens"]
    assert b["loss"] == pytest.approx(a["loss"], abs=1e-6)
    _assert_same(_weights(skip), _weights(keep), 1e-6)
