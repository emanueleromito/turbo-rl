# Carry-over mode

In strict mode a slow answer is cancelled when the step closes, and its prompt starts again later.
The part already written is lost. Carry-over mode keeps it: slow answers go on while the trainer
updates the weights, and join a later step.

The price is that those answers come from slightly older weights. The loss corrects for this, and
answers that are too old are thrown away.

Use it when a few long answers dominate the step time. Set this in `my_run.yaml`, which already has
LoRA on:

```yaml
mode: carryover
train:
  max_version_lag: 1      # train on answers at most one update old
```

Then watch these in `steps.jsonl`:

- `lagged_token_share`: how much of the batch came from older weights.
- `stale_groups`: how many groups were thrown away for being too old. If it is high, raise
  `max_version_lag`, or shorten the answers.
- `mismatch_kl/1`: how far the older weights are from the current ones.

Some [loss variants](loss-variants.md) only do something in this mode. Now is the time to look at
them.

## Without LoRA

A full model cannot be loaded in two versions at once. With `carryover_drain` the engine finishes
all running answers before it takes the new weights:

```yaml
model:
  lora: {enabled: false}
mode: carryover
train:
  carryover_drain: true
```

With drain, every batch after the first is one version old, so `agreement_gap` is empty from step 2
on.

## In detail

1. **Keep requests in flight.** The scheduler keeps `ceil(prompts_per_step * over_request)` groups
   running (`over_request` is 1.5 by default here). With drain it also keeps fewer than `2 * need`
   groups open in total.
2. **Train while generating.** When `need` scored groups are waiting, the trainer updates while the
   engines keep decoding. With drain, no new group starts during the update.
3. **Drop stale groups.** After the update, scored groups older than
   `version - train.max_version_lag` go back to the queue; running groups that old are cancelled.
4. **Sync.** The new weights are loaded. The old adapter stays loaded until the answers that started
   on it finish, while new requests use the new one. With drain, the scheduler first waits for
   every running answer.
5. **Last step.** All running groups are cancelled. Their prompts are saved in the checkpoint,
   as are the [scored answers still waiting](resume.md#in-detail).

|  | Strict | Carry-over |
|---|---|---|
| Data | Current weights only | Up to `train.max_version_lag` versions old |
| Fine-tuning | Full or LoRA | LoRA, or full with `train.carryover_drain` |
| Groups launched | `ceil(1.25 * need)` | `ceil(1.5 * need)` kept in flight |
| Slow answers at close | Cancelled, prompt queued | Keep decoding |
| Generation during the update | Only with tail fill, until the step closes | Continues (not with drain) |

The long queue and tail fill belong to strict mode and do nothing here. The off-policy correction
is described under [How the model learns](loss.md#in-detail).

Next: [loss variants](loss-variants.md).
