# Architecture

turbo-rl trains language models with reinforcement learning on tasks a program can check
(GRPO-style), on one GPU or on several machines. Its aim is to waste as little GPU time as
possible on small budgets, and to show where the time goes. Every GPU does both jobs
(generating and training), so the same code runs at every scale. Not covered: dedicated
generation-only or training-only GPU pools, tool-using agents, special handling for
mixture-of-experts models, a new RL algorithm, custom kernels. The model must fit on one GPU
beside its trainer share.

Five choices:

- **Keep the generation batch full.** A step ends when enough groups are done; slow answers are deferred or carried over.
- **Fill the tail with training.** When few answers are still generating, the GPUs start computing gradients on finished groups.
- **Do not generate answers that teach nothing.** An optional selector moves sampling away from task buckets where every answer gets the same score.
- **Make correctness measurable.** Every answer records which weights produced it, and the engine's and trainer's probabilities are compared.
- **Make evaluation leak-free by construction.** Tasks come from seeds; evaluation seeds are never used for training.

Why these choices: [BACKGROUND.md](BACKGROUND.md).

## Components

One loop, six components. The two that need a GPU share one pool.

| Component | Job | Code |
|---|---|---|
| Task source | Builds a problem from (task, seed, language, difficulty) and scores answers | `tasks/` |
| Prompt selector | Picks which task buckets to sample, from recent reward variance (off by default) | `selector.py` |
| Rollout engine | Generates answers; vLLM, or transformers for tests and CPU | `engine/` |
| Reward workers | CPU process pool that scores each answer as it finishes | `rewards/` |
| Trajectory buffer | Tokens, engine log-probabilities, weight version, reward per answer | `buffer.py` |
| Trainer | PyTorch GRPO update, LoRA optional | `trainer/` |
| Scheduler, controller | Over-request, long queue, tail fill, weight sync; step loop, eval, checkpoints | `scheduler.py`, `controller.py` |
| Profiler | Assigns every GPU-second to generate, train, sync or idle | `profiler/` |

Every GPU hosts one engine replica and one trainer rank. Orchestration is plain Python: asyncio
for requests, one worker process per GPU, ZeroMQ between machines.

## Rollout engine

- **A step closes on count.** The engine keeps a fixed number of requests in flight. The step closes when the required number of complete groups has finished.
- **Unfinished answers.** In strict mode their prompts go to a long queue and rerun together later. In carry-over mode they keep decoding and join a later batch.
- **One weight version per answer.** With LoRA, the old adapter stays loaded until the answers that started on it finish; new requests use the new adapter (`max_version_lag + 1` adapters are loaded at most).
- **Groups share a prompt.** The G answers to one prompt share the prefix cache.
- **Straggler stop** (`rollout.straggler_stop`, off by default). When at least 75% of a group's answers have finished and the unfinished ones are all past 128 tokens, those are stopped; at most 5% of the engine's slots per step (as in TailRoll). A stopped answer's loss is masked after its last token. Answers that hit the token limit are left out of the loss (guard `drop_truncated`).
- **One engine per GPU.** Moving requests between engines mid-decode is not implemented. Speculative decoding is not implemented.

## GPU scheduling

Every GPU runs one worker process holding an engine replica and a trainer rank. The trainer
ranks form one PyTorch DDP job (NCCL). Strict mode is the default.

|  | Strict | Carry-over |
|---|---|---|
| Data | Fully on-policy | Up to `max_version_lag` weight versions old |
| Fine-tuning | Full or LoRA | LoRA only |
| In-flight requests | 1.25 times the step's requirement | 1.5 times |
| When a step closes | Slow prompts go to a long queue | Running answers keep decoding |
| Generation during the update | Paused | Continues |

**Strict mode**

1. Launch 1.25 times the prompts the step needs, each with G answers.
2. Keep the first groups to finish. Cancel the others and move their prompts to the long queue.
3. When the long queue holds a full step of prompts, run them together with no over-request. Slow prompts are delayed, never dropped (RollPacker's tail batching).
4. Tail fill: once half of the needed groups are scored and fewer than half of the engine's slots are busy, trainer ranks compute gradients on finished groups. The one optimizer step happens after the last group, so the update equals a normal on-policy step.
5. Copy new weights into each engine on its own GPU, then start the next step.

**Carry-over mode**

1. Engines hold 1.5 times the step's requirement in flight.
2. When enough groups are scored, the trainer updates while engines keep decoding.
3. The new adapter is loaded beside the old one. Running answers finish on the old one.
4. A group older than `max_version_lag` is dropped and its prompt re-queued.

**Memory split.** Each engine may use `rollout.engine_memory_fraction` of GPU memory (default 0.45); the trainer rank uses the rest.

**No orchestrator.** One machine: Python multiprocessing. Several: SSH or Slurm. Rank 0 also runs the controller.

## Running on several machines

Each machine runs one worker per GPU; all workers join one training job.

- **Weights never travel over the network.** DDP exchanges gradients (adapter gradients with LoRA). Each engine copies weights from the trainer rank on its own GPU.
- **Messages.** The controller (rank 0) talks to workers over ZeroMQ: prompts out; token ids, log-probabilities and rewards back. A per-run token (`TURBO_RL_TOKEN`) authenticates workers.
- **Scoring is local.** Each machine runs its own reward pool.
- **Balanced batches.** Each rank trains on answers generated on its own GPU; the controller moves answers only to even out counts.
- **One queue, one counter.** The long queue, step counter and weight version live in the controller.
- **Launch.** `cluster.launcher`: `local` (default), `ssh` (hosts file, passwordless SSH, same package and model path on every machine), `slurm` (`srun`).
- **Failures.** A lost worker stops the run. A checkpoint is written every `cluster.checkpoint_every_steps` steps (weights, optimizer, queues, random state, step); `turbo-rl train <config> --resume <run_dir>` continues from it.
- **Profiler.** Each worker logs locally; timestamps are corrected with a clock offset measured at start; the controller merges the logs.

With full fine-tuning, gradient exchange depends on network speed. Fallback: LoRA.

## Staleness and correctness

**Recorded per answer:** token ids, the engine's log-probability per sampled token, the weight version, the reward.

**Fresh data (version lag 0).** One optimizer step per batch. The policy ratio compares the trainer's log-probabilities with a detached copy of themselves, so it is 1 at the update and the engine's numbers are not used (as TRL's GRPO loss with one iteration).

**Lagged data (carry-over only).** The decoupled objective of AReaL:

    L = -E[ w * min(r*A, clip(r, 1-eps, 1+eps)*A) ],  r = pi_theta / pi_prox,  w = min(pi_prox / pi_behav, cap)

The proximal policy is the trainer's weights before the update, the behaviour policy is the engine's recorded log-probabilities. `eps` is `train.clip_epsilon` (0.2), `cap` is `train.is_weight_cap` (2.0). `w` is per token and detached.

**Staleness bound.** `train.max_version_lag` (default 1). Older groups are dropped and re-queued. The profiler reports the share of lagged tokens per step (`lagged_token_share`).

**Agreement check.** Before the first update, `check.agreement_samples` answers (default 64) are generated and the engine's and trainer's log-probabilities on the sampled tokens are compared. The run stops if the mean absolute difference is above `check.agreement_max_gap` (default 0.02 nats; NaN also stops it). The same statistic is logged every step, with a warning above the limit.

**Sampling.** Temperature 1.0 (`rollout.temperature`), no top-p or top-k.

**Precision.** `model.dtype`: `bf16` (default) or `fp16`. fp16 skips a step when the gradient norm is not finite.

**Reproducibility.** Config, seeds and package versions are logged per run. Sampling is seeded per request from the run seed, step and prompt index.

## Tasks, rewards and evaluation

A task name, a seed and a language fully determine a problem.

**Task sources** (`tasks.source`): `rlvr_taskgen` (wraps `rlvr-taskgen`, installed from a checkout) and `jsonl` (a fixed file, scored by exact match after stripping spaces; format in `tasks/jsonl.py`). A source has `tasks()`, `languages(task)`, `build(...)` and `score(...)`.

**Splits**

- Training seeds: 0 to 999,999,999. Evaluation seeds: from 1,000,000,000. The training sampler raises on an evaluation seed.
- `tasks.held_out_tasks` are never used for training in any language; the sampler raises on them.
- Benchmarks (`eval.benchmarks`) are JSONL files used for evaluation only.

**Matched runs.** With `tasks.matched: true`, the (task, seed, difficulty) sequence depends only on the run seed, the task list and `items_per_task`, so runs that differ in language see the same problems in the same order. The selector is forced off. Batch composition can still differ slightly (over-request depends on timing); the logs hold the prompts per step.

**Reward guards** (`rewards.guards`, applied in order; defaults reproduce the multilingual pilot):

1. `answer_tag`: score only the text inside the `<answer>` tag.
2. `format_bonus`: add `rewards.format_bonus` (0.1) for a well-formed reply.
3. `min_working`: pay out only if at least `rewards.min_working_chars` (50) characters come before the answer tag.
4. `drop_truncated`: exclude replies that hit the token limit from the loss.

**Zero-variance groups.** A group whose answers all got the same reward has zero advantage; it adds exactly 0 to the loss and is not trained on. The share is logged as `zero_variance_share`.

**Prompt selector** (`tasks.selector: adaptive`). Works on buckets (task, difficulty, language). For each bucket: a moving average (smoothing 0.1) of the share of groups with identical rewards; sampling weight = 1 minus that share, floor 0.1.

**Reward workers.** Process pool, `rewards.timeout_seconds` (5) per answer. A timeout or checker error scores 0 and is counted.

**Evaluation.** Every `eval.every_steps` (50) and at the end: greedy decoding on `eval.seeds_per_task` (100) evaluation seeds per training task and per held-out task, plus each benchmark, per language.

## Measurement

The profiler is always on. Two sources: the engine reports busy slots, the trainer reports forward and backward passes; a background thread samples NVML utilisation and memory at 20 Hz as a cross-check. NVML only says a kernel was running, not that it did useful work.

| Metric | Definition |
|---|---|
| GPU time split | Share of each step spent generating, training, syncing weights, or idle, per GPU |
| Slot fill | Mean busy decode slots divided by maximum slots, while generating |
| Bubble ratio | 1 minus total engine busy time divided by (engines times step duration), as in TailRoll |
| Tokens per second | Generated tokens divided by wall-clock time |
| Step time | Wall-clock seconds per optimizer step |
| Time to target | Wall-clock time until the 20-step mean training reward first reaches a set value |
| Zero-variance share | Share of groups where every answer scored the same |
| Lagged-token share | Share of trained tokens from an older weight version |
| Engine-trainer gap | Mean absolute log-probability difference, in nats |
| GPU-hours | GPUs times wall-clock hours, including start-up |

`turbo-rl profile -- <command>` wraps any command (for example a TRL run) with the NVML sampler and a wall clock, so baselines are measured with the same instrument.

**Ablation ladder.** Each mechanism is one config flag: (1) plain synchronous loop (`configs/pilot_sync.yaml`), (2) over-request and long queue, (3) tail fill, (4) carry-over mode, (5) adaptive selector.
