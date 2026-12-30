# How the model learns

You have prompts and scores. This page follows one group of answers from its scores to a change in
the weights.

## From scores to advantages

Say a prompt got 8 answers, 2 of them right. The right ones scored 1.1, the others 0.1, and the
group's average is 0.35. What counts is the distance from that average, the **advantage**: positive
for the 2 right answers, negative for the other 6. The update makes the first kind more likely and
the second kind less likely.

Now say all 8 were right, or all 8 wrong. Every answer sits exactly on the average, so every
advantage is zero and the group teaches nothing. turbo-rl sees this before training and skips those
groups, which saves the GPU time and leaves the update unchanged.

In `steps.jsonl`, `zero_variance_share` is the share of such groups. If it stays high, your tasks
are too easy or too hard for the model. [Choosing the problems](prompts.md) deals with that.

## Settings to know

| Setting | What it does |
|---|---|
| `train.learning_rate` | How far each update moves the weights |
| `train.warmup_steps` | Raise the learning rate slowly over the first steps |
| `train.max_grad_norm` | Cap on the size of one update |
| `train.micro_batch` | Answers per forward pass. Lower it if training runs out of memory |
| `train.micro_batch_tokens` | Tokens per forward pass, padding included: answers times (longest prompt + longest answer). Short answers then go in larger batches than long ones. A single answer over the budget goes alone. `train.micro_batch`, when set, still applies. Off by default |
| `rollout.group_size` | More answers per prompt give a better average, and cost more time |

The defaults give plain GRPO, and that is the right place to start. When you have a reason to
change the loss, see [Loss variants](loss-variants.md).

## In detail

For each answer the buffer has the token ids, the engine's log-prob of each sampled token, the
weight version and the reward. The trainer (`trainer/`):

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

Next: [check that engine and trainer agree](agreement.md).
