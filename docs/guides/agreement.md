# Engine/trainer agreement

Before the first update, a run compares the log-probs of the engine and the trainer. [How the check works](../how-it-works/loss.md#agreement-between-engine-and-trainer).

If the gap is above `check.agreement_max_gap`, the run stops before the first update and prints
the gap. Things to try:

- `model.dtype: fp16`. The only note on bf16 vs fp16 is a comment in
  `configs/big_carryover.yaml`; it has not been measured with a script.
- `loss.mismatch: correct`: go on, and weight the loss by the engine/trainer ratio.
- `loss.mismatch: warn`: go on, without correction.
- A higher `check.agreement_max_gap`. You then train with a known mismatch, so do it on purpose.
