# Loss and agreement

For each answer the buffer has the token ids, the engine's log-prob of each sampled token, the
weight version and the reward. The trainer (`trainer/`, `loss.py`):

1. **Shaping.** `loss.length_penalty` subtracts `lambda * tokens` from the reward, at most 1, only
   in groups where some reward is above 0 (prime-rl). `loss.overlong_buffer` and
   `loss.overlong_penalty` give DAPO's soft penalty over the last tokens before the limit.
2. **Advantage.** Reward minus the group mean, divided by the group std
   (`loss.scale_rewards: group`) or not (`none`, Dr.GRPO).
3. **Zero groups.** A group whose answers all got the same reward has zero advantage and adds
   nothing to the gradient. It is not forwarded at all, unless `train.train_zero_advantage: true`
   (as TRL does; the gradient is the same, a CPU test checks this).
4. **Ratio.** Trainer log-probs are computed in float32, with logits divided by
   `rollout.temperature`. There is one optimizer step per batch. On fresh answers the ratio is the
   trainer's log-prob against a detached copy of itself, so it is 1 at the update; this matches
   TRL's GRPO loss with one iteration. So `loss.clip_low` / `clip_high` (Clip-Higher), `cispo` and
   `sapo` only change the gradient on lagged answers.
5. **Lagged answers** (carry-over only) use AReaL's decoupled loss:

    ```text
    L = -E[ w * min(r*A, clip(r, 1-eps_low, 1+eps_high)*A) ]
    r = pi_theta / pi_prox,   w = min(pi_prox / pi_behav, train.is_weight_cap)
    ```

    `pi_prox` is the trainer before the update, `pi_behav` the engine's recorded log-probs. `w` is
    per token and detached; `eps` is `train.clip_epsilon` (0.2) unless `loss.clip_low/high` are set.
    `loss.max_staleness` removes answers older than that many versions from the loss. All tokens of
    an answer share one version, so this drops whole answers.

6. **Mismatch correction** (`loss.mismatch: correct`). Every token's loss is weighted by the
   detached trainer/engine ratio `exp(logp_trainer - logp_engine)`, as TRL and OpenRLHF do.
   `loss.correction` sets the `level` (`token`, or `sequence`: the log-ratio summed over the
   answer), the `mode` (`truncate`: clamp to `[floor, cap]`; `mask`: weight 0 outside) and the
   bounds. The defaults are TRL's: sequence, mask, cap 3. IcePop is token, mask, floor 0.5, cap 5.
   In this mode lagged answers take this weight instead of the decoupled one.
7. **Objective and aggregation.** `loss.objective`: `clip` (PPO), `cispo`, `sapo`.
   `loss.aggregation`: `token` (mean over all tokens of the step), `sequence` (mean per answer),
   `prompt` (mean per group), `fixed` (sum / (answers x `rollout.max_new_tokens`), Dr.GRPO).
8. **Step.** Gradient clip at `train.max_grad_norm`, AdamW, linear warm-up then constant. In fp16 a
   step with a non-finite gradient norm is skipped.

The `loss:` defaults give the plain loss bit for bit (`tests/test_loss.py`).

| Key | Source |
|---|---|
| `scale_rewards: none`, `aggregation: fixed` | Dr.GRPO, arXiv 2503.20783 |
| `clip_low`, `clip_high`, `overlong_buffer` | DAPO, arXiv 2503.14476 (Eq. 13) |
| `objective: cispo`, `sapo` | arXiv 2506.13585, 2511.20347 |
| `length_penalty` | prime-rl |
| `mismatch: correct`, `correction` | TRL, OpenRLHF (TIS, MIS), IcePop |
| Decoupled loss for lagged answers | AReaL |

## Agreement between engine and trainer

Before the first update, the controller generates `ceil(check.agreement_samples / group_size)`
groups and compares the engine's and the trainer's log-probs on the sampled tokens. The gap is the
mean absolute difference, in nats. If it is above `check.agreement_max_gap` (0.02), the run stops
when `loss.mismatch: stop` (the default) or when the gap is NaN. With `correct` or `warn` it logs a
warning and goes on. The gap of every step is also logged (`agreement_gap` in `steps.jsonl`), with
a warning above the max; it never stops the run.

The mismatch KL `k3 = r - 1 - log r` (r the trainer/engine ratio) is logged per staleness bin:
`mismatch_kl/0`, `/1`, `/2-3`, `/4-7`, `/8+` (lag in versions).

With QLoRA (`model.quantize: nf4`) the trainer loads the base in 4 bits (NF4, double quantization,
compute in `model.dtype`) and trains the adapter only. The engine serves the same 4-bit base by
default, so the gap compares like with like. `model.engine_quantized: false` serves the bf16 base;
the gap then also holds the quantization error.

Sampling uses `rollout.temperature` (1.0 by default) with `top_p=1.0` and `top_k=0`. Each request
has its own seed, the SHA-256 of `run_seed:step:index`.
