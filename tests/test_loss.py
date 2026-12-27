import pytest
import torch

from conftest import make_model
from turbo_rl.trainer.ddp import completion_logps
from turbo_rl.trainer.loss import decoupled_loss, group_advantages, grpo_loss


def test_group_advantages():
    adv = group_advantages(torch.tensor([1.0, 0.0, 1.0, 0.0, 0.5, 0.5, 0.5, 0.5]), 4)
    r = torch.tensor([1.0, 0.0, 1.0, 0.0])
    assert torch.allclose(adv[:4], (r - 0.5) / (r.std() + 1e-4))
    assert torch.equal(adv[4:], torch.zeros(4))  # zero-variance group


def test_decoupled_loss_reduces_to_grpo():
    torch.manual_seed(0)
    lp = torch.randn(3, 5, requires_grad=True)
    adv, mask = torch.tensor([1.0, -0.5, 2.0]), torch.ones(3, 5)
    same = decoupled_loss(lp, lp.detach(), lp.detach(), adv, mask, 15)
    assert torch.allclose(same, grpo_loss(lp, adv, mask, 15))
    # importance weight min(prox / behav, cap) scales each token, never above the cap
    behav = lp.detach() - 5.0
    capped = decoupled_loss(lp, lp.detach(), behav, adv, mask, 15, cap=2.0)
    assert torch.allclose(capped, 2.0 * grpo_loss(lp, adv, mask, 15))


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_grpo_loss_matches_trl(tmp_path, tokenizer, temperature):
    """Same loss value and gradients as TRL 1.20.0 GRPOTrainer._compute_loss (dapo, no KL)."""
    pytest.importorskip("trl")
    datasets = pytest.importorskip("datasets")
    from trl import GRPOConfig, GRPOTrainer

    model = make_model(tokenizer).float()
    args = GRPOConfig(output_dir=str(tmp_path), per_device_train_batch_size=4, num_generations=4,
                      max_completion_length=6, use_vllm=False, report_to=[], use_cpu=True,
                      bf16=False, logging_steps=1, temperature=temperature)
    data = datasets.Dataset.from_dict({"prompt": ["a"] * 4})
    trainer = GRPOTrainer(model=model, reward_funcs=lambda completions, **kw: [0.0] * 4,
                          args=args, train_dataset=data, processing_class=tokenizer)
    trainer.current_gradient_accumulation_steps = 1
    model = trainer.model.train()
    g = torch.Generator().manual_seed(1)
    p_ids = torch.randint(0, 200, (4, 5), generator=g)
    p_mask = torch.tensor([[1] * 5, [0, 1, 1, 1, 1], [0, 0, 1, 1, 1], [1] * 5])
    c_ids = torch.randint(0, 200, (4, 6), generator=g)
    c_mask = torch.tensor([[1] * 6, [1] * 4 + [0] * 2, [1] * 2 + [0] * 4, [0] * 6])  # last: masked
    adv = torch.tensor([1.0, -1.0, 0.5, 2.0])
    n_tokens = int(c_mask.sum())
    inputs = {"prompt_ids": p_ids, "prompt_mask": p_mask, "completion_ids": c_ids,
              "completion_mask": c_mask, "advantages": adv,
              "num_items_in_batch": torch.tensor(float(n_tokens))}

    theirs = trainer._compute_loss(model, inputs)
    theirs.backward()
    grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    ours = grpo_loss(completion_logps(model, p_ids, p_mask, c_ids, c_mask, temperature), adv,
                     c_mask.float(), n_tokens)
    ours.backward()
    assert abs(ours.item() - theirs.item()) < 1e-5
    for a, p in zip(grads, model.parameters()):
        assert torch.allclose(a, p.grad, atol=1e-5)


# -- loss options --------------------------------------------------------------------------

def _old_grpo(logps, advantages, mask, n_tokens, eps=0.2):
    """The loss before `loss:` existed, copied, as the reference for the defaults."""
    a = advantages.unsqueeze(1)
    ratio = torch.exp(logps - logps.detach())
    clipped = torch.min(ratio * a, torch.clamp(ratio, 1 - eps, 1 + eps) * a)
    return -(clipped * mask).sum() / max(n_tokens, 1)


def _old_decoupled(logps, prox, behav, advantages, mask, n_tokens, eps=0.2, cap=2.0):
    a = advantages.unsqueeze(1)
    ratio = torch.exp(logps - prox.detach())
    w = torch.exp(prox - behav).clamp(max=cap).detach()
    clipped = torch.min(ratio * a, torch.clamp(ratio, 1 - eps, 1 + eps) * a)
    return -(w * clipped * mask).sum() / max(n_tokens, 1)


def _grad(fn, x):
    x = x.detach().clone().requires_grad_(True)
    out = fn(x)
    out.backward()
    return out.detach(), x.grad


def test_defaults_are_the_old_loss_bit_for_bit():
    torch.manual_seed(0)
    lp = torch.randn(3, 5)
    adv, mask = torch.tensor([1.0, -0.5, 2.0]), torch.tensor([[1.0] * 5, [1.0] * 3 + [0.0] * 2,
                                                             [1.0] * 4 + [0.0]])
    behav = lp - torch.rand(3, 5)
    for new, old in [(lambda x: grpo_loss(x, adv, mask, 12, 0.2),
                      lambda x: _old_grpo(x, adv, mask, 12, 0.2)),
                     (lambda x: decoupled_loss(x, x.detach(), behav, adv, mask, 12, 0.2, 2.0),
                      lambda x: _old_decoupled(x, x.detach(), behav, adv, mask, 12, 0.2, 2.0))]:
        (a, ga), (b, gb) = _grad(new, lp), _grad(old, lp)
        assert torch.equal(a, b) and torch.equal(ga, gb)
    rewards = torch.rand(16)
    r = rewards.view(-1, 4)
    old = torch.nan_to_num((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1)
    assert torch.equal(group_advantages(rewards, 4), old)


def _cfg(**loss):
    from turbo_rl.config import Config

    return Config.model_validate({"rollout": {"group_size": 2, "max_new_tokens": 10},
                                  "loss": loss})


def _rollouts(lengths, rewards, in_loss=None):
    from turbo_rl.engine.base import Rollout
    from turbo_rl.tasks.base import Problem

    in_loss = in_loss or [True] * len(lengths)
    out = []
    for i, (n, r, keep) in enumerate(zip(lengths, rewards, in_loss)):
        x = Rollout(Problem("t", i, "en", 0, "?"), i // 2, [5] * n, [-1.0] * n, "", 0, "stop",
                    in_loss=keep)
        x.reward = r
        out.append(x)
    return out


def test_dr_grpo_advantages_have_no_std():
    from turbo_rl.trainer.loss import step_advantages

    rs = _rollouts([3, 3, 3, 3], [1.0, 0.0, 0.5, 0.5])
    assert step_advantages(rs, _cfg(scale_rewards="none")) == pytest.approx([0.5, -0.5, 0, 0])
    scaled = step_advantages(rs, _cfg())
    assert scaled[0] == pytest.approx(0.5 / (2 ** -0.5 + 1e-4))


def test_overlong_penalty_is_dapo_eq_13():
    from turbo_rl.trainer.loss import overlong_penalty

    # L_max 10, L_cache 4: 0 up to 6 tokens, then -(|y| - 6) / 4, -1 past 10
    assert [overlong_penalty(n, 10, 4) for n in (0, 6, 7, 8, 10, 11)] == \
        pytest.approx([0, 0, -0.25, -0.5, -1.0, -1.0])
    assert overlong_penalty(8, 10, 4, penalty=0.5) == pytest.approx(-0.25)
    assert overlong_penalty(11, 10, 0) == 0.0


def test_shaped_rewards():
    from turbo_rl.trainer.loss import shaped_rewards

    rs = _rollouts([2, 9, 4, 8], [1.0, 1.0, 0.0, 0.0])
    assert shaped_rewards(rs, _cfg()) == [1.0, 1.0, 0.0, 0.0]
    assert shaped_rewards(rs, _cfg(overlong_buffer=4)) == pytest.approx([1.0, 0.25, 0.0, -0.5])
    # the second group has no positive reward: not charged
    assert shaped_rewards(rs, _cfg(length_penalty=0.1)) == pytest.approx([0.8, 0.1, 0.0, 0.0])
    big = shaped_rewards(_rollouts([20, 1], [1.0, 0.0]), _cfg(length_penalty=0.1))
    assert big == pytest.approx([0.0, -0.1])  # at most 1 per answer


@pytest.mark.parametrize("aggregation", ["token", "sequence", "prompt", "fixed"])
def test_aggregations(aggregation):
    """sum_i w_i sum_t l_it / sum_i u_i, as the trainer divides, against the plain formula."""
    from turbo_rl.trainer.loss import row_weights

    lengths, keep = [2, 4, 3, 5, 1, 6], [True, True, True, True, False, True]
    rs = _rollouts(lengths, [0.0] * 6, keep)
    cfg = _cfg(aggregation=aggregation)
    cfg.rollout.group_size = 3
    torch.manual_seed(0)
    tok = [torch.rand(n) for n in lengths]  # per-token losses
    live = [i for i in range(6) if keep[i]]
    w = row_weights(rs, cfg)
    if aggregation == "token":
        assert w is None
        w = [1.0] * 6
    units = sum(w[i] * (10 if aggregation == "fixed" else lengths[i]) for i in live)
    ours = sum(w[i] * tok[i].sum() for i in live) / units
    if aggregation == "token":
        want = torch.cat([tok[i] for i in live]).mean()
    elif aggregation == "sequence":
        want = torch.stack([tok[i].mean() for i in live]).mean()
    elif aggregation == "prompt":
        groups = [[i for i in live if i // 3 == g] for g in range(2)]
        want = torch.stack([torch.cat([tok[i] for i in grp]).mean() for grp in groups]).mean()
    else:
        want = sum(tok[i].sum() for i in live) / (len(live) * 10)
    assert ours == pytest.approx(float(want))
    assert w[4] == 0.0 or aggregation == "token"


@pytest.mark.parametrize("level", ["token", "sequence"])
@pytest.mark.parametrize("mode", ["truncate", "mask"])
def test_is_weights(level, mode):
    from turbo_rl.config import CorrectionConfig
    from turbo_rl.trainer.loss import is_weights

    trainer = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    engine = torch.tensor([[-2.0, 0.5, 0.0], [-0.1, -0.1, 7.0]])  # last token is padding
    mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]])
    w = is_weights(trainer, engine, mask, CorrectionConfig(level=level, mode=mode, cap=3.0,
                                                           floor=0.5))
    raw = torch.exp(torch.tensor([[2.0, -0.5, 0.0], [0.1, 0.1, 0.0]]))
    if level == "sequence":
        raw = torch.exp(torch.tensor([[1.5], [0.2]]))
    out = (raw.clamp(0.5, 3.0) if mode == "truncate"
           else torch.where((raw < 0.5) | (raw > 3.0), 0.0, raw))
    assert torch.allclose(w, out)


def test_icepop_is_token_mask_in_the_band():
    """IcePop (arXiv 2510.18855 Eq. 2): keep k = pi_train / pi_infer in [0.5, 5], 0 outside."""
    from turbo_rl.config import CorrectionConfig
    from turbo_rl.trainer.loss import is_weights

    k = torch.tensor([[0.4, 0.5, 1.0, 5.0, 5.1]])
    w = is_weights(k.log(), torch.zeros(1, 5), torch.ones(1, 5),
                   CorrectionConfig(level="token", mode="mask", floor=0.5, cap=5.0))
    assert torch.allclose(w, torch.tensor([[0.0, 0.5, 1.0, 5.0, 0.0]]))


def test_mismatch_k3_and_bins():
    from turbo_rl.trainer.loss import STALENESS_BINS, mismatch_k3, staleness_bin

    assert torch.equal(mismatch_k3(torch.zeros(3), torch.zeros(3)), torch.zeros(3))
    log_r = torch.tensor([0.3, -0.7])
    assert torch.allclose(mismatch_k3(log_r, torch.zeros(2)), log_r.exp() - 1 - log_r)
    assert [STALENESS_BINS[staleness_bin(n)] for n in (0, 1, 2, 3, 4, 7, 8, 100)] == \
        ["0", "1", "2-3", "2-3", "4-7", "4-7", "8+", "8+"]


@pytest.mark.parametrize("case", ["dr_grpo", "grpo", "clip_higher", "cispo", "sapo",
                                  "token_truncate", "token_mask", "sequence_truncate",
                                  "sequence_mask"])
def test_options_match_trl(tmp_path, tokenizer, case):
    """Loss value and gradients as TRL 1.20.0 GRPOTrainer._compute_loss with the same option."""
    pytest.importorskip("trl")
    datasets = pytest.importorskip("datasets")
    from trl import GRPOConfig, GRPOTrainer

    from turbo_rl.config import CorrectionConfig, LossConfig
    from turbo_rl.trainer.loss import is_weights

    model = make_model(tokenizer).float()
    loss_type = {"dr_grpo": "dr_grpo", "grpo": "grpo", "cispo": "cispo",
                 "sapo": "sapo"}.get(case, "dapo")
    args = GRPOConfig(output_dir=str(tmp_path), per_device_train_batch_size=4, num_generations=4,
                      max_completion_length=6, use_vllm=False, report_to=[], use_cpu=True,
                      bf16=False, logging_steps=1, loss_type=loss_type,
                      epsilon_high=0.28 if case == "clip_higher" else None)
    data = datasets.Dataset.from_dict({"prompt": ["a"] * 4})
    trainer = GRPOTrainer(model=model, reward_funcs=lambda completions, **kw: [0.0] * 4,
                          args=args, train_dataset=data, processing_class=tokenizer)
    trainer.current_gradient_accumulation_steps = 1
    model = trainer.model.train()
    g = torch.Generator().manual_seed(1)
    p_ids = torch.randint(0, 200, (4, 5), generator=g)
    p_mask = torch.tensor([[1] * 5, [0, 1, 1, 1, 1], [0, 0, 1, 1, 1], [1] * 5])
    c_ids = torch.randint(0, 200, (4, 6), generator=g)
    c_mask = torch.tensor([[1] * 6, [1] * 4 + [0] * 2, [1] * 2 + [0] * 4, [1] * 3 + [0] * 3])
    adv = torch.tensor([1.0, -1.0, 0.5, 2.0])
    n_tokens = int(c_mask.sum())
    inputs = {"prompt_ids": p_ids, "prompt_mask": p_mask, "completion_ids": c_ids,
              "completion_mask": c_mask, "advantages": adv,
              "num_items_in_batch": torch.tensor(float(n_tokens))}
    corr = None
    if "_" in case and case not in ("dr_grpo", "clip_higher"):
        level, mode = case.split("_")
        with torch.no_grad():
            lp0 = completion_logps(model, p_ids, p_mask, c_ids, c_mask)
        engine = lp0 + 0.3 * torch.randn(lp0.shape, generator=g)
        trainer.use_vllm = trainer.vllm_importance_sampling_correction = True
        trainer.vllm_importance_sampling_mode = case
        trainer.vllm_importance_sampling_clip_min, trainer.vllm_importance_sampling_clip_max = (
            0.8, 1.2)
        inputs["sampling_per_token_logps"] = engine
        corr = CorrectionConfig(level=level, mode=mode, floor=0.8, cap=1.2)

    theirs = trainer._compute_loss(model, inputs)
    theirs.backward()
    grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    lc = LossConfig(objective=case if case in ("cispo", "sapo") else "clip")
    lp = completion_logps(model, p_ids, p_mask, c_ids, c_mask)
    mask = c_mask.float()
    kw = {"objective": lc.objective, "loss_cfg": lc,
          "eps_high": 0.28 if case == "clip_higher" else None}
    if corr is not None:
        kw["weights"] = is_weights(lp, engine, mask, corr)
    if case in ("grpo", "sapo"):  # TRL: sequence aggregation, w = 1 / T_i, u = 1 per answer
        ours = grpo_loss(lp, adv, mask, 4, row_weights=1 / mask.sum(1), **kw)
    elif case == "dr_grpo":  # fixed aggregation: u = token limit per answer
        ours = grpo_loss(lp, adv, mask, 4 * 6, **kw)
    else:
        ours = grpo_loss(lp, adv, mask, n_tokens, **kw)
    ours.backward()
    assert abs(ours.item() - theirs.item()) < 1e-5
    for a, p in zip(grads, model.parameters()):
        assert torch.allclose(a, p.grad, atol=1e-5)
