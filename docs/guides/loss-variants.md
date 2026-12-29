# Loss variants

The default loss is plain GRPO. turbo-rl also has the changes proposed in several papers. Whether
one of them helps on your tasks has not been measured, so change one thing at a time and compare
the evaluations.

**DAPO.** Lets good answers gain probability faster (Clip-Higher), and takes reward away gradually
from answers that come close to the token limit. This is the one to add to `my_run.yaml`:

```yaml
loss:
  clip_high: 0.28
  overlong_buffer: 128     # the last 128 tokens; must be below rollout.max_new_tokens
```

**Dr.GRPO.** Does not divide by the spread of the group's scores, nor by the length of the answers:

```yaml
loss:
  scale_rewards: none
  aggregation: fixed
```

**CISPO and SAPO.** Other ways to limit the update:

```yaml
loss:
  objective: cispo         # or sapo
```

**IcePop.** Ignores tokens on which [engine and trainer disagree](agreement.md) too much:

```yaml
loss:
  mismatch: correct
  correction: {level: token, mode: mask, floor: 0.5, cap: 5.0}
```

**Length penalty.** Takes this much reward away per token, in groups where some answer scored:

```yaml
loss:
  length_penalty: 0.0002
```

!!! note "Some need carry-over"
    Clip bounds, CISPO and SAPO limit how far the model may move from the weights that wrote an
    answer. In strict mode those are the current weights, so these three change nothing there. They
    act only on the older answers of [carry-over mode](carry-over.md).

All settings are in the [config reference](../reference/config.md), and the formulas under
[How the model learns](loss.md#in-detail).

Next: [follow a run](logging.md).
