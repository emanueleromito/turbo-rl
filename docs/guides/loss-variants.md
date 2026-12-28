# Loss variants

The defaults give plain GRPO. Some recipes:

```yaml
loss:                      # Dr.GRPO
  scale_rewards: none
  aggregation: fixed
```

```yaml
loss:                      # DAPO: Clip-Higher and overlong shaping
  clip_high: 0.28
  overlong_buffer: 256     # must be below rollout.max_new_tokens
```

```yaml
loss:                      # IcePop
  mismatch: correct
  correction: {level: token, mode: mask, floor: 0.5, cap: 5.0}
```

On fresh answers the ratio is 1, so clip bounds, CISPO and SAPO change the gradient only on
lagged answers (carry-over). Whether any variant helps on your tasks has not been measured.
