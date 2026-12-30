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


@pytest.mark.parametrize("budget", ["one token", "two rows", "everything"])
def test_token_budget_bounds_micro_batches(tokenizer, budget, monkeypatch):
    """No micro-batch of more than one row is over the budget after padding, and the gradients
    are those of the fixed-size path."""
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: contextlib.nullcontext())
    from turbo_rl.trainer import ddp

    rollouts, adv = _batch()
    prompt = len(ddp.encode_prompt(tokenizer, rollouts[0].problem, False))
    # forwarded rows have 2, 3, 5 and 7 completion tokens
    tokens = {"one token": 1, "two rows": 2 * (prompt + 3), "everything": 10**6}[budget]
    fixed = _trainer(tokenizer, max_grad_norm=1e9)
    budgeted = _trainer(tokenizer, max_grad_norm=1e9, micro_batch=None,
                        micro_batch_tokens=tokens)
    want, out_want = _step_grads(fixed, rollouts, adv)

    shapes, collate = [], ddp.collate

    def spy(*a, **kw):
        out = collate(*a, **kw)
        shapes.append((out[0].size(0), out[0].size(1) + out[2].size(1)))
        return out

    monkeypatch.setattr(ddp, "collate", spy)
    got, out_got = _step_grads(budgeted, rollouts, adv)
    assert all(n == 1 or n * width <= tokens for n, width in shapes)
    sizes = [n for n, _ in shapes]
    assert sum(sizes) == out_got["forwarded_rollouts"] == 4
    if budget == "one token":
        assert sizes == [1, 1, 1, 1]
    elif budget == "two rows":
        assert sizes[0] == 2 and len(sizes) > 1
    else:
        assert sizes == [4]
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-5)
    assert out_got == pytest.approx(out_want, abs=1e-3)


def test_token_budget_keeps_the_row_cap_and_the_order_of_logps(tokenizer, monkeypatch):
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: contextlib.nullcontext())
    rollouts, _ = _batch()
    plain = _trainer(tokenizer)
    both = _trainer(tokenizer, micro_batch_tokens=10**6)
    assert [len(mb) for mb in both._micro_batches(rollouts)] == [2, 2, 2]
    tight = _trainer(tokenizer, micro_batch=None, micro_batch_tokens=1)
    for a, b in zip(tight.logps(rollouts[::-1]), plain.logps(rollouts[::-1])):
        assert a == pytest.approx(b, abs=1e-5)


def _dropout_model(tokenizer, arch):
    """A tiny random model whose config has dropout above 0: GPT-2 has `nn.Dropout` modules (0.1
    by default), Qwen3 an `attention_dropout` number."""
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    if arch == "gpt2":
        return GPT2LMHeadModel(GPT2Config(
            vocab_size=len(tokenizer), n_embd=32, n_layer=2, n_head=4, n_positions=1024,
            eos_token_id=tokenizer.eos_token_id, bos_token_id=tokenizer.eos_token_id))
    model = make_model(tokenizer)
    for layer in model.model.layers:
        layer.self_attn.attention_dropout = 0.5
    return model


@pytest.mark.parametrize("arch", ["gpt2", "qwen3"])
@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_logps_run_without_dropout(tokenizer, arch, lora, checkpointing):
    cfg = Config.model_validate({"model": {"lora": {"enabled": lora, "rank": 4, "alpha": 8},
                                           "gradient_checkpointing": checkpointing},
                                 "train": {"micro_batch": 2}})
    trainer = Trainer(cfg, tokenizer, _dropout_model(tokenizer, arch))
    rollouts, _ = _batch()
    assert trainer.model.training
    first, second = trainer.logps(rollouts), trainer.logps(rollouts)
    trainer.model.eval()
    assert first == second == trainer.logps(rollouts)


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


# -- loss options --------------------------------------------------------------------------

def _loss_trainer(tokenizer, mode="strict", **loss):
    cfg = Config.model_validate({
        "mode": mode, "loss": loss,
        "train": {"learning_rate": 1e-3, "micro_batch": 2, "max_grad_norm": 1e9}})
    return Trainer(cfg, tokenizer, make_model(tokenizer))


def _step_grads(trainer, rollouts, adv, weights=None):
    """Gradients the optimizer sees, and the step's output."""
    seen, step = {}, trainer.opt.step

    def spy(*a, **kw):
        seen.update({id(p): p.grad.clone() for p in trainer.params})
        return step(*a, **kw)

    trainer.opt.step = spy
    out = trainer.step(rollouts, adv, weights)
    trainer.opt.step = step
    return [seen[id(p)] for p in trainer.params], out


def _reference_grads(tokenizer, rollouts, adv, row_loss):
    """Gradients of sum_i row_loss(logps_i, adv_i, mask_i) on a fresh copy of the model."""
    from turbo_rl.trainer.ddp import collate, completion_logps

    t = _loss_trainer(tokenizer)
    loss = 0
    for r, a in zip(rollouts, adv):
        p_ids, p_mask, c_ids, c_mask = collate(tokenizer, [r], "cpu")
        lp = completion_logps(t.lm, p_ids, p_mask, c_ids, c_mask)
        loss = loss + row_loss(lp, torch.tensor([a]), c_mask.float())
    loss.backward()
    return [p.grad for p in t.params]


def _old_grpo(logps, advantages, mask, n_tokens, eps=0.2):
    a = advantages.unsqueeze(1)
    ratio = torch.exp(logps - logps.detach())
    clipped = torch.min(ratio * a, torch.clamp(ratio, 1 - eps, 1 + eps) * a)
    return -(clipped * mask).sum() / max(n_tokens, 1)


def test_default_loss_is_the_old_token_mean(tokenizer, monkeypatch):
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: contextlib.nullcontext())
    rollouts, adv = _batch()
    live = [(r, a) for r, a in zip(rollouts, adv) if r.in_loss]
    n = sum(len(r.token_ids) for r, _ in live)
    want = _reference_grads(tokenizer, [r for r, _ in live], [a for _, a in live],
                            lambda lp, a, m: _old_grpo(lp, a, m, n))
    got, out = _step_grads(_loss_trainer(tokenizer), rollouts, adv)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
    assert "is_weight_mean" not in out and "stale_masked_tokens" not in out
    assert out["mismatch_kl/0"] > 0 and out["mismatch_kl/1"] is None


def test_sequence_aggregation_in_the_trainer(tokenizer, monkeypatch):
    """Mean over the in-loss answers of each answer's token mean (zero advantage ones count)."""
    from turbo_rl.trainer.loss import row_weights

    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: contextlib.nullcontext())
    rollouts, adv = _batch()
    live = [(r, a) for r, a in zip(rollouts, adv) if r.in_loss]
    want = _reference_grads(tokenizer, [r for r, _ in live], [a for _, a in live],
                            lambda lp, a, m: _old_grpo(lp, a, m, m.sum()) / len(live))
    t = _loss_trainer(tokenizer, aggregation="sequence")
    got, _ = _step_grads(t, rollouts, adv, row_weights(rollouts, t.cfg))
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)


def test_correction_with_agreeing_logprobs_is_the_plain_step(tokenizer, monkeypatch):
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: contextlib.nullcontext())
    rollouts, adv = _batch()
    plain = _loss_trainer(tokenizer)
    corrected = _loss_trainer(tokenizer, mismatch="correct")
    for r, lp in zip(rollouts, plain.logps(rollouts)):
        r.logprobs = lp
    a, out_a = _step_grads(plain, rollouts, adv)
    b, out_b = _step_grads(corrected, rollouts, adv)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=0, atol=1e-6)
    assert out_b["is_weight_mean"] == pytest.approx(1.0, abs=1e-5)
    assert out_b["is_masked_share"] == 0.0
    assert out_b["mismatch_kl/0"] == pytest.approx(0.0, abs=1e-6)


def test_correction_masks_far_answers(tokenizer):
    """Engine log-probs 5 nats below the trainer's on every token: every answer's weight is
    above the cap of 3, so sequence masking leaves no gradient and no weight moves."""
    rollouts, adv = _batch()
    t = _loss_trainer(tokenizer, mismatch="correct")
    for r, lp in zip(rollouts, t.logps(rollouts)):
        r.logprobs = [x - 5.0 for x in lp]
    before = _weights(t)
    got, out = _step_grads(t, rollouts, adv)
    assert all(torch.equal(g, torch.zeros_like(g)) for g in got)
    assert out["is_masked_share"] == 1.0 and out["is_weight_mean"] == 0.0
    _assert_same(before, _weights(t), 0)


@pytest.mark.parametrize("max_staleness", [None, 1])
def test_staleness_bins_and_mask(tokenizer, max_staleness):
    from turbo_rl.trainer.loss import mismatch_k3

    rollouts, adv = _batch()
    t = _loss_trainer(tokenizer, mode="carryover", max_staleness=max_staleness)
    t.version = 3
    for r, v in zip(rollouts, [3, 2, 3, 1, 3, 0]):  # lags 0 1 0 2 (out of loss) 3
        r.version = v
    fresh = t.logps(rollouts[:1])[0]
    kl0 = float(mismatch_k3(torch.tensor(fresh), torch.tensor(rollouts[0].logprobs)).mean())
    out = t.step(rollouts, adv)
    assert out["mismatch_kl/0"] == pytest.approx(kl0, rel=1e-4)  # row 2 has zero advantage
    assert out["mismatch_kl/1"] is not None
    assert out["mismatch_kl/4-7"] is None and out["mismatch_kl/8+"] is None
    in_loss = sum(len(r.token_ids) for r in rollouts if r.in_loss)
    if max_staleness is None:
        assert out["mismatch_kl/2-3"] is not None and out["trained_tokens"] == in_loss
        assert "stale_masked_tokens" not in out
    else:  # lags 2 and 3 leave the loss
        stale = len(rollouts[3].token_ids) + len(rollouts[5].token_ids)
        assert out["mismatch_kl/2-3"] is None and out["stale_masked_tokens"] == stale
        assert out["trained_tokens"] == in_loss - stale and out["forwarded_rollouts"] == 2
