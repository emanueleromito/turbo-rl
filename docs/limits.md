# Known limits

What turbo-rl does not do, does badly, or has not shown. Planned work is in the [roadmap](roadmap.md).

## Not measured

These parts are built and tested on the CPU, but have no GPU result yet:

- The mismatch correction (`loss.mismatch: correct`) on a real vLLM run.
- Any loss variant, refill, the adaptive selector or the curriculum on held-out accuracy.
- Whether speculative decoding (`rollout.speculative_ngram_tokens`) helps. In one 5-step run on
  Qwen3-0.6B-Base it was slower: 1347 against 1656 tokens per second.
- Two real machines. The path is tested on one machine only, with workers over loopback and fake
  `ssh`, `srun` and `scontrol`. The Modal arm `two-machines` is written but has not run.
- The TRL baselines `sleep`, `dapo` and `async`. Only `colocate` has been run (see [Results](results.md)).

The GPU evidence is the short checks in `tests/test_gpu.py` and one report: one seed, 15 steps,
one model size (`experiments/first-gpu-runs/`). Its limits are in its own section 5 and in [Results](results.md).

## Speed

- When answers are short and the engine's slots are already mostly full, over-request and tail
  fill have little idle time to win back. On small models, where training takes about as long as
  generation, the gain is small. This is a property of the workload, not a bug.
  `rollout.over_request: 1.0` and `train.tail_fill: false` turn both off.
- Skipping zero-advantage groups saves the most time on tasks the model always or never solves.
  On a balanced task mix the gain is smaller.
- Carry-over with LoRA serves two adapters at once while old answers finish, which may slow the
  engine (4% on Qwen3-0.6B-Base, `tests/test_gpu.py`). `train.carryover_drain` serves one version at a time instead, but the engine idles while
  the last answers finish.
- With full fine-tuning across machines, the gradient exchange is limited by the network. LoRA
  sends far less.

## Training signal

- Straggler stopping (off by default) cuts the longest answers, up to 5% of the engine's slots per
  step. The `drop_truncated` guard leaves answers that hit the token limit out of the loss. Both
  lean training towards short answers. They are counted in `steps.jsonl` (`stopped_answers`,
  `truncated_share`); if they grow, raise `rollout.max_new_tokens`.
- Carry-over trains on answers up to `train.max_version_lag` versions old.
- `tasks.matched: true` gives the same problem order, but batches can still differ a little,
  because over-request depends on timing.

## Engine/trainer agreement

The engine and the trainer can disagree on log-probs. The trainer computes them in float32; what
is left is rounding in the two forward passes, which code cannot remove.

- The check before the first update stops the run when the gap is above
  `check.agreement_max_gap` (0.02 nats) and `loss.mismatch` is `stop` (the default), or when the
  gap is NaN. With `correct` or `warn`, it only warns. The gap of each later step is logged and
  never stops the run.
- bf16 can fail the check on small models: the gap was 0.028 to 0.029 on Qwen3-0.6B-Base, against
  0.0036 with fp16. The first GPU report measured 0.0105 with bf16 on Qwen3-4B.
- **QLoRA does not pass the check.** The gap was 0.0765 nats with the 4-bit engine, above the 0.02
  limit, for a reason not found yet. See [LoRA and QLoRA](guides/lora.md#qlora).
- With `train.carryover_drain` the per-step gap is empty after step 1, because no answer is fresh.
- With QLoRA and `model.engine_quantized: false`, the engine serves the bf16 base and the trainer
  the 4-bit one. The gap then holds the quantization error too, and the check may need a higher
  threshold.

## Scale and hardware

- The model must fit on one GPU next to its trainer rank. Tensor-parallel inference and sharded
  training are not built. If memory is tight, lower `rollout.engine_memory_fraction` first, then
  use LoRA or QLoRA.
- QLoRA needs the vLLM engine and a CUDA GPU.
- vLLM is pinned and installs on Linux only. `engine/vllm_compat.py` checks every internal path
  at start and refuses other versions unless `TURBO_RL_VLLM_ANY_VERSION=1`.
- The CPU tests do not use vLLM. vLLM sampling, speculative decoding and adapter serving are only
  checked by `tests/test_gpu.py`.

## Failures, checkpoints and control

- A lost worker stops the run. With `cluster.max_restarts` (0 by default) the controller restarts
  all workers, not only the lost one, and resumes from the last checkpoint, so the steps since
  then are trained again. It does not wait for a machine to come back: on `ssh` or `slurm` the
  same hosts must still be reachable. A W&B run receives the repeated steps twice.
- Checkpoints are stored on the run dir's disk only; S3 or GCS is not built.
- A carry-over checkpoint does not hold the answers waiting in the buffer. After a resume their
  prompts are generated again, so the run can differ from one that never stopped. Strict mode
  resumes exactly.
- The control API changes keys from the next step on. Only `train.learning_rate` is kept in the
  checkpoint. Setting `run.steps` to a step already passed ends the run after the current step,
  without the final evaluation.

## Measurement

- NVML utilisation shows only that a kernel was running, not that it did useful work.
- Model FLOP/s and MFU count 2N FLOPs per generated token and 6N per trained token (4N with LoRA),
  and leave out attention, so they are lower bounds.
- `--baseline async` differs from turbo-rl in ways TRL does not let us turn off: it drops
  zero-spread groups before the loss, packs a step by tokens (so a step can hold more than
  `prompts_per_step * group_size` answers), masks tokens whose engine/trainer ratio is outside
  [0.5, 5], and cannot leave truncated answers out. It also runs one trainer GPU beside one server
  GPU, so the GPU count is not like for like. `compare_efficiency.py` reads its answers per step
  from TRL's log.

## Tasks

- rlvr-taskgen tasks carry that repository's limits: most non-English wording has not been
  reviewed by native speakers (see that repository's own docs). Some difficulty levels fail to build for
  a few tasks; `scripts/check_difficulty.py` lists them.
- verifiers envs: single-turn only. Tool, image, multi-turn and group-scored envs are refused.
  `is_truncated` is always passed as False, so in eval a truncated reply can still score.
