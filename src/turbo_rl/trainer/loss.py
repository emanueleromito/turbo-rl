"""GRPO losses as pure functions on tensors.

Shapes: `logps`, `mask` and the other per-token tensors are (B, T); `advantages` is (B,).
`n_tokens` is the number of in-loss tokens of the whole optimizer step, so summing the losses of
the micro-batches gives the token mean over the step (TRL 1.20.0 `loss_type="dapo"`, its default).
"""

from __future__ import annotations

import torch


def group_advantages(rewards: torch.Tensor, group_size: int) -> torch.Tensor:
    """(r - group mean) / (group std + 1e-4), unbiased std, as TRL `scale_rewards="group"`."""
    r = rewards.view(-1, group_size)
    adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)
    return torch.nan_to_num(adv, nan=0.0).view(-1)


def _clipped(ratio, advantages, eps):
    a = advantages.unsqueeze(1)
    return torch.min(ratio * a, torch.clamp(ratio, 1 - eps, 1 + eps) * a)


def grpo_loss(logps, advantages, mask, n_tokens, eps: float = 0.2) -> torch.Tensor:
    """Fresh data, one optimizer step per batch: the ratio is against a detached copy of `logps`
    (equal to 1 in value), so the engine's log-probabilities are not used."""
    ratio = torch.exp(logps - logps.detach())
    return -(_clipped(ratio, advantages, eps) * mask).sum() / max(n_tokens, 1)


def decoupled_loss(logps, prox_logps, behav_logps, advantages, mask, n_tokens,
                   eps: float = 0.2, cap: float = 2.0) -> torch.Tensor:
    """Lagged data (AReaL): r = pi_theta / pi_prox, w = min(pi_prox / pi_behav, cap) per token,
    detached. `prox_logps` are the trainer's before the update, `behav_logps` the engine's."""
    ratio = torch.exp(logps - prox_logps.detach())
    w = torch.exp(prox_logps - behav_logps).clamp(max=cap).detach()
    return -(w * _clipped(ratio, advantages, eps) * mask).sum() / max(n_tokens, 1)
