# Carry-over mode

```yaml
mode: carryover
model:
  lora: {enabled: true}
train: {max_version_lag: 1}
```

Answers that are still decoding when a step closes join a later step, instead of being
cancelled. Use it when a few long answers dominate the step time. For full fine-tuning add
`train.carryover_drain: true`: the engine then serves one weight version at a time. With drain, every batch after the first is
one version old, so `agreement_gap` is empty from step 2 on. Logged per
step: `lagged_token_share`, `stale_groups` and `mismatch_kl/<lag>`.
