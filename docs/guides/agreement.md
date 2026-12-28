# Engine/trainer agreement

Before the first update, a run compares the log-probs of the engine and the trainer. [How the check works](../how-it-works/loss.md#agreement-between-engine-and-trainer).

If the gap is above `check.agreement_max_gap`, the run stops before the first update and prints
the gap. Things to try:

- `model.dtype: fp16`. On Qwen3-0.6B-Base the gap was 0.028 to 0.029 with bf16
  in three starts, and 0.0036 with fp16 (`tests/test_gpu.py`, one L4). The example configs use fp16.
- `loss.mismatch: correct`: go on, and weight the loss by the engine/trainer ratio.
- `loss.mismatch: warn`: go on, without correction.
- A higher `check.agreement_max_gap`. You then train with a known mismatch, so do it on purpose.
