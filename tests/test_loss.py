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
