"""GRPO losses as pure functions on tensors.

Shapes: `logps`, `mask` and the other per-token tensors are (B, T); `advantages` is (B,).
`n_tokens` is the number of in-loss tokens of the whole optimizer step, so summing the losses of
the micro-batches gives the token mean over the step (TRL 1.20.0 `loss_type="dapo"`, its default).

The variants of `loss:` in the config live here too. One optimizer step is taken per batch, so the
policy ratio pi_theta / pi_old is 1 in value: PPO clipping (and Clip-Higher) never acts, and the
CISPO and SAPO gradients equal the clipped one. What changes the update is the engine/trainer
weight (`is_weights`), the advantages and the aggregation.
"""

from __future__ import annotations

import math

import torch

# version lag bins for the mismatch KL, log2 as prime-rl's `mismatch_kl_by_staleness`
STALENESS_BINS = ("0", "1", "2-3", "4-7", "8+")


def group_advantages(rewards: torch.Tensor, group_size: int, scale: bool = True) -> torch.Tensor:
    """(r - group mean) / (group std + 1e-4), unbiased std, as TRL `scale_rewards="group"`.
    `scale=False`: r - group mean only (Dr.GRPO, arXiv 2503.20783 section 3.1; TRL
    `scale_rewards="none"`)."""
    r = rewards.view(-1, group_size)
    adv = r - r.mean(1, keepdim=True)
    if scale:
        adv = adv / (r.std(1, keepdim=True) + 1e-4)
    return torch.nan_to_num(adv, nan=0.0).view(-1)


def overlong_penalty(length: int, max_len: int, buffer: int, penalty: float = 1.0) -> float:
    """DAPO soft overlong punishment (arXiv 2503.14476, Eq. 13), scaled by `penalty` as verl's
    `overlong_buffer.penalty_factor`: 0 up to max_len - buffer, then falling linearly to
    -penalty at max_len, -penalty past it."""
    if buffer <= 0 or length <= max_len - buffer:
        return 0.0
    if length > max_len:
        return -penalty
    return (max_len - buffer - length) / buffer * penalty


def shaped_rewards(rollouts, cfg) -> list[float]:
    """Rewards the advantages are computed from: the task reward plus DAPO overlong shaping and
    the length penalty r - min(1, lambda * tokens) (prime-rl's `cost` with output tokens only).
    As prime-rl, a group in which no answer has a positive reward is not charged the length
    penalty. The defaults return the rewards unchanged."""
    lc, g = cfg.loss, cfg.rollout.group_size
    out = [float(r.reward) for r in rollouts]
    if lc.overlong_buffer:
        out = [x + overlong_penalty(len(r.token_ids), cfg.rollout.max_new_tokens,
                                    lc.overlong_buffer, lc.overlong_penalty)
               for x, r in zip(out, rollouts)]
    if lc.length_penalty:
        for i in range(0, len(rollouts), g):
            grp = rollouts[i : i + g]
            if any(r.reward > 0 for r in grp):
                for j, r in enumerate(grp, i):
                    out[j] -= min(1.0, lc.length_penalty * len(r.token_ids))
    return out


def step_advantages(rollouts, cfg) -> list[float]:
    """Advantages of a batch of whole groups, in order."""
    rewards = torch.tensor(shaped_rewards(rollouts, cfg))
    return group_advantages(rewards, cfg.rollout.group_size,
                            cfg.loss.scale_rewards == "group").tolist()


def row_weights(rollouts, cfg) -> list[float] | None:
    """Per-answer weight w of the loss sum for `loss.aggregation`, or None for the token mean.
    The trainer divides sum_i w_i * sum_t loss_it by sum_i u_i, u_i = w_i * T_i (w_i * the token
    limit for `fixed`). So:
      token    w=1,      u=T_i: mean over the step's tokens (TRL `dapo`)
      sequence w=1/T_i,  u=1: mean over answers of each answer's token mean (TRL `grpo`)
      prompt   w=1/T_g,  u=T_i/T_g: mean over groups of each group's token mean (prime-rl
               `loss_aggregation="prompt"`), T_g = in-loss tokens of the group
      fixed    w=1,      u=token limit: sum / (answers x max_new_tokens) (Dr.GRPO; TRL `dr_grpo`)
    Out-of-loss answers get weight 0. Needs whole groups, so the scheduler computes it."""
    agg = cfg.loss.aggregation
    if agg == "token":
        return None

    def n(r):
        return len(r.token_ids) if r.in_loss else 0

    if agg == "fixed":
        return [1.0 if r.in_loss else 0.0 for r in rollouts]
    if agg == "sequence":
        return [1.0 / n(r) if n(r) else 0.0 for r in rollouts]
    g = cfg.rollout.group_size
    out = []
    for i in range(0, len(rollouts), g):
        grp = rollouts[i : i + g]
        total = sum(map(n, grp))
        out += [1.0 / total if total and n(r) else 0.0 for r in grp]
    return out


def is_weights(trainer_logps, engine_logps, mask, cfg) -> torch.Tensor:
    """Detached importance weight pi_trainer / pi_engine on the sampled tokens, as TRL 1.20.0's
    vLLM importance sampling correction (`vllm_importance_sampling_mode`): the log ratio is
    summed over the answer at sequence level; `truncate` clamps the weight to [floor, cap] (TIS,
    Yao et al. 2025 "Your efficient RL framework secretly brings you off-policy RL training"),
    `mask` sets it to 0 outside (MIS). IcePop (arXiv 2510.18855, Eq. 2) is token level, mask,
    floor 0.5, cap 5. `cfg` is `loss.correction`. Returns (B, T) or (B, 1)."""
    diff = torch.nan_to_num((trainer_logps.detach() - engine_logps) * mask, nan=0.0)
    if cfg.level == "sequence":
        diff = diff.sum(-1, keepdim=True)
    raw = torch.exp(diff)
    lo = -math.inf if cfg.floor is None else cfg.floor
    hi = math.inf if cfg.cap is None else cfg.cap
    if cfg.mode == "truncate":
        if cfg.floor is None and cfg.cap is None:
            return raw
        return raw.clamp(min=cfg.floor, max=cfg.cap)
    return raw.masked_fill((raw < lo) | (raw > hi), 0.0)


def mismatch_k3(trainer_logps, engine_logps) -> torch.Tensor:
    """Per-token estimate of KL(engine || trainer) on engine samples: k3 = r - 1 - log r,
    r = pi_trainer / pi_engine (Schulman, "Approximating KL divergence", 2020). >= 0."""
    log_r = trainer_logps.detach() - engine_logps
    return torch.exp(log_r) - 1 - log_r


def staleness_bin(lag: int) -> int:
    """Index in STALENESS_BINS of a version lag."""
    return min(max(lag, 0).bit_length(), len(STALENESS_BINS) - 1)


def _clipped(ratio, advantages, eps, eps_high=None):
    """PPO clipped surrogate; `eps_high` is DAPO's Clip-Higher (arXiv 2503.14476, Eq. 10)."""
    a = advantages.unsqueeze(1)
    high = eps if eps_high is None else eps_high
    return torch.min(ratio * a, torch.clamp(ratio, 1 - eps, 1 + high) * a)


def _surrogate(logps, ratio, advantages, eps, eps_high, objective, lc):
    """Per-token objective to maximise (B, T)."""
    if objective == "clip":
        return _clipped(ratio, advantages, eps, eps_high)
    a = advantages.unsqueeze(1)
    if objective == "cispo":
        # CISPO (MiniMax-M1, arXiv 2506.13585, Eq. 4-5), as TRL `loss_type="cispo"`:
        # sg(min(r, eps_max)) * A * log pi_theta
        return torch.clamp(ratio, max=lc.cispo_cap).detach() * a * logps
    # SAPO (arXiv 2511.20347), as TRL `loss_type="sapo"`: sigmoid(tau (r - 1)) * 4 / tau * A,
    # tau = tau_pos for A > 0, tau_neg otherwise
    tau = torch.where(a > 0, lc.sapo_tau_pos, lc.sapo_tau_neg)
    return torch.sigmoid(tau * (ratio - 1)) * 4 / tau * a


def grpo_loss(logps, advantages, mask, n_tokens, eps: float = 0.2, *, eps_high=None,
              objective: str = "clip", loss_cfg=None, weights=None, row_weights=None,
              ) -> torch.Tensor:
    """Fresh data, one optimizer step per batch: the ratio is against a detached copy of `logps`
    (equal to 1 in value), so the engine's log-probabilities are not used.
    `weights` (B, T) or (B, 1): detached per-token factor (importance weights); `row_weights`
    (B,): per-answer factor (aggregation). Both None: the plain loss."""
    ratio = torch.exp(logps - logps.detach())
    if objective == "clip" and eps_high is None:
        per_token = _clipped(ratio, advantages, eps)
    else:
        per_token = _surrogate(logps, ratio, advantages, eps, eps_high, objective, loss_cfg)
    if weights is not None:
        per_token = per_token * weights
    if row_weights is not None:
        per_token = per_token * row_weights.unsqueeze(1)
    return -(per_token * mask).sum() / max(n_tokens, 1)


def decoupled_loss(logps, prox_logps, behav_logps, advantages, mask, n_tokens,
                   eps: float = 0.2, cap: float = 2.0, *, eps_high=None, objective="clip",
                   loss_cfg=None, row_weights=None) -> torch.Tensor:
    """Lagged data (AReaL): r = pi_theta / pi_prox, w = min(pi_prox / pi_behav, cap) per token,
    detached. `prox_logps` are the trainer's before the update, `behav_logps` the engine's."""
    ratio = torch.exp(logps - prox_logps.detach())
    w = torch.exp(prox_logps - behav_logps).clamp(max=cap).detach()
    if objective == "clip" and eps_high is None:
        per_token = _clipped(ratio, advantages, eps)
    else:
        per_token = _surrogate(logps, ratio, advantages, eps, eps_high, objective, loss_cfg)
    per_token = w * per_token
    if row_weights is not None:
        per_token = per_token * row_weights.unsqueeze(1)
    return -(per_token * mask).sum() / max(n_tokens, 1)
