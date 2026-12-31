# Known limits

What turbo-rl does not do, does badly, or has not shown. Planned work is in the [roadmap](roadmap.md).

## Not measured

These parts are built and tested on the CPU, but not yet measured on a GPU:

- The full run (`configs/full.yaml`), with all its features on at once.
- The mismatch correction (`loss.mismatch: correct`) on a real vLLM run.
- Any loss variant, refill, the adaptive selector or the curriculum on held-out accuracy.
- Whether speculative decoding (`rollout.speculative_ngram_tokens`) helps.
- GPU memory use and step time with a token budget per micro-batch (`train.micro_batch_tokens`).
- Saving a QLoRA adapter from real 4-bit weights, and `turbo-rl eval` on it. The CPU tests stand in
  float weights for the 4-bit base and use the `hf` engine.
- Resuming a carry-over run with its saved answers on the vLLM engine.
- The temperature behind vLLM's log-probs of greedy (evaluation) answers, as written with
  `logging.sample_tokens`.
- Two real machines. The path is tested on one machine only, with workers over loopback and fake
  `ssh`, `srun` and `scontrol`.
- Ray (`cluster.launcher: ray`). It is tested with a fake module only, not with a real Ray cluster.
- Kubernetes (`cluster.launcher: kubernetes`). No real cluster: `kubectl` is faked in the tests.
- SkyPilot (`cluster.launcher: skypilot`, `examples/skypilot.yaml`). Only its environment
  variables are faked in the tests; the task has not been launched.
- `turbo-rl worker --gpu all` on real GPUs. It is tested with a faked GPU count and workers on the
  CPU.
- Waiting for a real machine that went away (`cluster.restart_wait_seconds`).
- Copying checkpoints to a real S3 or GCS bucket and resuming from it (`cluster.checkpoint_url`).
  The tests use fsspec's `memory://` filesystem, so neither `s3fs` nor `gcsfs` has been run, and
  upload and download time are not measured.
- SwanLab logging (`logging.swanlab`). It is tested with a fake module only, not with the real
  package or service.
- The heartbeat (`TURBO_RL_HEARTBEAT_URL`). It is tested against a local server only, over HTTP, not
  with a monitoring service.

## Speed

- When answers are short and the engine's slots are already mostly full, over-request and tail
  fill have little idle time to win back. On small models, where training takes about as long as
  generation, the gain is small. This is a property of the workload, not a bug.
  `rollout.over_request: 1.0` and `train.tail_fill: false` turn both off.
- Skipping zero-advantage groups saves the most time on tasks the model always or never solves.
  On a balanced task mix the gain is smaller.
- Carry-over with LoRA serves two adapters at once while old answers finish, which may slow the
  engine. `train.carryover_drain` serves one version at a time instead, but the engine idles while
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
  gap is NaN. With `correct` or `warn`, it only warns. It runs again on a resume or restart from a
  checkpoint, where a gap above the limit only warns. The gap of each later step is logged and
  never stops the run.
- bf16 can fail the check on small models: the gap was 0.028 to 0.029 on Qwen3-0.6B-Base, against
  0.0036 with fp16.
- **QLoRA does not pass the check.** The gap was 0.0765 nats with the 4-bit engine, above the 0.02
  limit, for a reason not found yet. See [LoRA and QLoRA](guides/lora.md#qlora).
- With `train.carryover_drain` the per-step gap is empty after step 1, because no answer is fresh.
- With QLoRA and `model.engine_quantized: false`, the engine serves the bf16 base and the trainer
  the 4-bit one. The gap then holds the quantization error too, and the check may need a higher
  threshold.

## Scale and hardware

- Mixture-of-experts models, and separate GPUs for generation and training, are not supported.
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
  the workers and resumes from the last checkpoint, so the steps since then are trained again. On
  `ssh` or `slurm` the restart uses the same hosts. `cluster.restart_wait_seconds` (0 by default)
  sets how long it keeps trying while one of them is away.
- Restarting only the lost worker is not built. All workers share one torch process group, which
  cannot take a replacement, and the vLLM engine lives in the same process and uses that group. A
  replacement has to load the model from the start anyway and the others would wait for it, so all
  of them are started again.
- A carry-over run does not resume exactly. Answers still being written or scored at the save are
  lost, and their prompts are generated again from the first token, with a new seed and the weights
  of the checkpoint. Which groups finish first depends on timing, so a carry-over run is not
  repeatable even without a stop. On several GPUs a saved answer may be trained on another GPU than
  the one that wrote it. Strict mode resumes exactly.
- The control API changes keys from the next step on. Only `train.learning_rate` is kept in the
  checkpoint. After an automatic restart the changes stay in effect, also for the repeated steps
  that first ran before the change. Setting `run.steps` to a step already passed ends the run after the current step,
  without the final evaluation.

## Measurement

- NVML utilisation shows only that a kernel was running, not that it did useful work.
- Model FLOP/s and MFU count 2N FLOPs per generated token and 6N per trained token (4N with LoRA),
  and leave out attention, so they are lower bounds.

## Tasks

- One prompt, one answer. Multi-turn tasks, tools and agents are not supported yet; the plan is in the
  [roadmap](roadmap.md#multi-turn-tasks).
- verifiers envs: single-turn only. Tool, image, multi-turn and group-scored envs are refused.
  An env that ignores the `is_truncated` flag can still score a cut-off reply.
