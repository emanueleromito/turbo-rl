# Engine/trainer agreement

Two programs run your model: vLLM writes the answers, PyTorch computes the update. For the same
text they should give every token the same probability. If they don't, the trainer corrects a model
that is slightly different from the one that wrote the answers, and nothing in the reward curve
tells you.

So turbo-rl checks before the first update. It writes a few answers, compares the two sets of
log-probs, and stops the run if the average gap is above `check.agreement_max_gap` (0.02). You can
find the gap of your run in the `agreement_check_gap` column of `turbo-rl report`.

## If the run stops

Try these in order:

1. **`model.dtype: fp16`.** Rounding is the usual cause, and bf16 rounds more than fp16. The example
   model does not pass with bf16, which is why the example configs use fp16.
2. **`loss.mismatch: correct`.** Go on, and weight the loss by how much the two disagree.
3. **`loss.mismatch: warn`.** Go on with no correction.
4. **A higher `check.agreement_max_gap`.** You then train with a known mismatch, so do it on
   purpose.

`my_run.yaml` already has `fp16`, so there is nothing to add. If you change the model, look at the
gap again.

## In detail

- The check generates `ceil(check.agreement_samples / group_size)` groups. The gap is the mean
  absolute difference on the sampled tokens, in nats. A gap that is not a number always stops the
  run.
- The check runs again when a run goes on from a checkpoint (`--resume`, or a restart after a lost
  worker), now on the trained weights. There a gap above the limit only warns, even with
  `loss.mismatch: stop`. A gap that is not a number, or no tokens to compare, still stops the run.
  A restart with no checkpoint begins again and can stop like a new run.
- The gap of every step is logged too (`agreement_gap` in `steps.jsonl`), with a warning above the
  limit. After the first update it never stops the run.
- The mismatch KL `k3 = r - 1 - log r`, with r the trainer/engine ratio, is logged by how many
  versions old the answers are: `mismatch_kl/0`, `/1`, `/2-3`, `/4-7`, `/8+`.
- Answers are sampled at `rollout.temperature` (1.0) with `top_p=1.0` and `top_k=0`. Each request
  has its own seed, the SHA-256 of `run_seed:step:index`.
- What `loss.correction` can do is under [How the model learns](loss.md#in-detail).

Next: [train only an adapter](lora.md).
