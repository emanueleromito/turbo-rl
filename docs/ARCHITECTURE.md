# Architecture

turbo-rl trains a language model with GRPO on tasks whose answers a program can check. Every GPU
holds one vLLM engine and one trainer rank, so the same code runs on one GPU or on many machines.
The model must fit on one GPU next to its share of the trainer. The goal is to keep each GPU busy
and to show where the time goes when it is not.

Out of scope: tool-using agents, multi-turn envs, mixture-of-experts models, separate generation
and training pools, and custom kernels. Every config key named here is listed with its default
in [CONFIG.md](CONFIG.md).

## Components

| Component | Job | Code |
|---|---|---|
| Task source | Builds a problem from (task, seed, language, difficulty) and scores answers | `tasks/` |
| Training sampler | The fixed order of training problems; asks the selector which to keep | `tasks/base.py` |
| Selector | Optional: weights or gates task buckets by recent results | `selector.py` |
| Rollout engine | Generates answers: vLLM, or plain transformers (`hf`) for tests and CPU | `engine/` |
| Reward pool | CPU processes that score each answer as soon as it finishes | `rewards/` |
| Buffer | Token ids, engine log-probs, weight version and reward of each answer | `buffer.py` |
| Trainer | The GRPO update, full or LoRA/QLoRA, one DDP rank per GPU | `trainer/` |
| Scheduler | Builds a step: which prompts run, when the step closes, tail fill, weight sync | `scheduler.py` |
| Controller | The step loop: agreement check, eval, checkpoints, logs, control API, restarts | `controller.py` |
| Cluster | Workers, launchers and the ZeroMQ transport | `cluster/` |
| Profiler | Assigns every GPU-second to generating, training, syncing or idle | `profiler/` |

How the processes are laid out (`controller.make_backends`):

- **One GPU (or CPU) with `cluster.launcher: local`.** The engine and the trainer run inside the
  controller process. There are no workers and no network.
- **More than one GPU, or any other launcher.** There is one worker process per GPU. Each worker
  holds that GPU's engine, trainer rank and a local reward pool. The controller is a separate
  process with no model. It talks to the workers over ZeroMQ (TCP, msgpack), also on one machine.
  The trainer ranks form one PyTorch DDP job over NCCL.

The controller holds the step counter, the weight version, the long queue and the sampler. It
sends prompts and receives token ids, log-probs and rewards. Weights never cross the network.
DDP exchanges gradients (only adapter gradients with LoRA), and each engine copies its weights
from the trainer rank on its own GPU.

`ClusterEngine` spreads the answers of each group over the engines, in equal shares; the remainder
goes to the least-loaded ranks. So the answers of one group can come from several GPUs. Before an
update, `assign_ranks` gives each answer to the rank that generated it, unless that rank already
has more than its share. The per-rank counts then differ by at most one.

`rollout.prompts_per_step` is the global batch. It is split over the ranks, so the same config
trains on the same amount of data on any number of GPUs.

## A step, in strict mode

`mode: strict` (the default) trains only on answers from the current weights. One step
(`StrictScheduler.run_step`):

1. **Pick prompts.** The step needs `need = rollout.prompts_per_step` groups and launches
   `n = ceil(need * rollout.over_request)` (1.25 by default). With `rollout.long_queue`, if the
   long queue holds at least `need` prompts, the step takes exactly `need` of them and no new ones.
   Otherwise it takes `n` new prompts. Without the long queue, queued prompts go first, then new
   ones, `n` in total.
2. **Generate.** Each prompt becomes a group of `rollout.group_size` answers. Each answer is scored
   by the reward pool as soon as it finishes.
3. **Tail fill** (`train.tail_fill`, on by default). When at least `need / 2` groups are scored and
   fewer than half the engine slots are busy, the trainer starts the forward and backward pass on
   the scored groups. Gradients add up; the optimizer steps once, after the last group. The update
   is the same as without tail fill.
4. **Close.** When `need` groups are scored, the step closes. The other groups are cancelled and
   their prompts go back to the queue: to the long queue, where they later run as a step of their
   own (RollPacker's tail batching), or to the front of the normal queue. Slow prompts are delayed,
   never dropped.
5. **Update.** Without tail fill, one `trainer.step` on all groups. With it, the last gradients and
   the optimizer step.
6. **Sync.** The new weights go into the engines (see "Weight sync"). The next step starts after.

With `rollout.refill` (see "Sampling"), step 4 counts only groups with signal.

## A step, in carry-over mode

`mode: carryover` does not cancel slow answers. They keep decoding and join a later step, so the
trainer can see answers from older weights.

1. **Keep requests in flight.** The scheduler keeps `ceil(prompts_per_step * over_request)` groups
   running (1.5 by default). With `train.carryover_drain` it also keeps fewer than `2 * need`
   groups open in total.
2. **Train while generating.** When the buffer holds `need` scored groups, the trainer updates
   while the engines keep decoding. With drain, no new group starts during the update.
3. **Drop stale groups.** After the update, scored groups older than
   `version - train.max_version_lag` go back to the queue; running groups that old are cancelled.
4. **Sync.** The new weights are loaded. Without drain, the old LoRA adapter stays loaded until the
   answers that started on it finish, while new requests use the new one. With drain, the
   scheduler first waits for every running answer, then loads the new weights, so only one
   version is served at a time.
5. **Last step.** All running groups are cancelled. Their prompts are in the queue that the next
   checkpoint saves.

Carry-over needs LoRA, or `train.carryover_drain: true` for full fine-tuning (a full model cannot
be served in two versions at once). `tests/test_gpu.py` measures how much a second loaded adapter
slows the engine and recommends drain above a 15% slowdown. That test has not been run yet.

|  | Strict | Carry-over |
|---|---|---|
| Data | Current weights only | Up to `train.max_version_lag` versions old |
| Fine-tuning | Full or LoRA | LoRA, or full with `train.carryover_drain` |
| Groups launched | `ceil(1.25 * need)` | `ceil(1.5 * need)` kept in flight |
| Slow answers at close | Cancelled, prompt requeued | Keep decoding |
| Generation during the update | Only with tail fill, until the step closes | Continues (not with drain) |

## Weight sync

`_sync` runs after every update.

1. Unload weight versions that no running answer uses. In carry-over mode with drain, the current
   version is not kept either, so only one version is loaded at a time.
2. Load the new weights, then unload again. At most `max_version_lag + 1` versions are loaded.

How the vLLM engine loads weights (`engine/vllm.py`):

- **Full fine-tuning.** The weights are copied in place with vLLM's `model.load_weights`
  (the `_checkpoint_wrapped_module.` prefix of gradient checkpointing is stripped). Then the
  prefix cache is reset.
- **LoRA.** The adapter is written to a temporary directory (`/dev/shm` when it exists) and added
  with `add_lora` as `LoRARequest` `v{version}`. Unloading calls `remove_lora`.

Each answer is generated by one weight version, and the buffer records it.

The vLLM engine uses vLLM internals. `engine/vllm_compat.py` lists every internal path it touches.
At start it checks the vLLM version against the pinned one and checks that each path exists. It
stops with the path that moved (`TURBO_RL_VLLM_ANY_VERSION=1` skips the version check).

## The loss path

For each answer the buffer has the token ids, the engine's log-prob of each sampled token, the
weight version and the reward. The trainer (`trainer/`, `loss.py`):

1. **Shaping.** `loss.length_penalty` subtracts `lambda * tokens` from the reward, at most 1, only
   in groups where some reward is above 0 (prime-rl). `loss.overlong_buffer` and
   `loss.overlong_penalty` give DAPO's soft penalty over the last tokens before the limit.
2. **Advantage.** Reward minus the group mean, divided by the group std
   (`loss.scale_rewards: group`) or not (`none`, Dr.GRPO).
3. **Zero groups.** A group whose answers all got the same reward has zero advantage and adds
   nothing to the gradient. It is not forwarded at all, unless `train.train_zero_advantage: true`
   (as TRL does; the gradient is the same, a CPU test checks this).
4. **Ratio.** Trainer log-probs are computed in float32, with logits divided by
   `rollout.temperature`. There is one optimizer step per batch. On fresh answers the ratio is the
   trainer's log-prob against a detached copy of itself, so it is 1 at the update; this matches
   TRL's GRPO loss with one iteration. So `loss.clip_low` / `clip_high` (Clip-Higher), `cispo` and
   `sapo` only change the gradient on lagged answers.
5. **Lagged answers** (carry-over only) use AReaL's decoupled loss:

       L = -E[ w * min(r*A, clip(r, 1-eps_low, 1+eps_high)*A) ]
       r = pi_theta / pi_prox,   w = min(pi_prox / pi_behav, train.is_weight_cap)

   `pi_prox` is the trainer before the update, `pi_behav` the engine's recorded log-probs. `w` is
   per token and detached; `eps` is `train.clip_epsilon` (0.2) unless `loss.clip_low/high` are set.
   `loss.max_staleness` removes answers older than that many versions from the loss. All tokens of
   an answer share one version, so this drops whole answers.
6. **Mismatch correction** (`loss.mismatch: correct`). Every token's loss is weighted by the
   detached trainer/engine ratio `exp(logp_trainer - logp_engine)`, as TRL and OpenRLHF do.
   `loss.correction` sets the `level` (`token`, or `sequence`: the log-ratio summed over the
   answer), the `mode` (`truncate`: clamp to `[floor, cap]`; `mask`: weight 0 outside) and the
   bounds. The defaults are TRL's: sequence, mask, cap 3. IcePop is token, mask, floor 0.5, cap 5.
   In this mode lagged answers take this weight instead of the decoupled one.
7. **Objective and aggregation.** `loss.objective`: `clip` (PPO), `cispo`, `sapo`.
   `loss.aggregation`: `token` (mean over all tokens of the step), `sequence` (mean per answer),
   `prompt` (mean per group), `fixed` (sum / (answers x `rollout.max_new_tokens`), Dr.GRPO).
8. **Step.** Gradient clip at `train.max_grad_norm`, AdamW, linear warm-up then constant. In fp16 a
   step with a non-finite gradient norm is skipped.

The `loss:` defaults give the plain loss bit for bit (`tests/test_loss.py`).

| Key | Source |
|---|---|
| `scale_rewards: none`, `aggregation: fixed` | Dr.GRPO, arXiv 2503.20783 |
| `clip_low`, `clip_high`, `overlong_buffer` | DAPO, arXiv 2503.14476 (Eq. 13) |
| `objective: cispo`, `sapo` | arXiv 2506.13585, 2511.20347 |
| `length_penalty` | prime-rl |
| `mismatch: correct`, `correction` | TRL, OpenRLHF (TIS, MIS), IcePop |
| Decoupled loss for lagged answers | AReaL |

### Agreement between engine and trainer

Before the first update, the controller generates `ceil(check.agreement_samples / group_size)`
groups and compares the engine's and the trainer's log-probs on the sampled tokens. The gap is the
mean absolute difference, in nats. If it is above `check.agreement_max_gap` (0.02), the run stops
when `loss.mismatch: stop` (the default) or when the gap is NaN. With `correct` or `warn` it logs a
warning and goes on. The gap of every step is also logged (`agreement_gap` in `steps.jsonl`), with
a warning above the max; it never stops the run.

The mismatch KL `k3 = r - 1 - log r` (r the trainer/engine ratio) is logged per staleness bin:
`mismatch_kl/0`, `/1`, `/2-3`, `/4-7`, `/8+` (lag in versions).

With QLoRA (`model.quantize: nf4`) the trainer loads the base in 4 bits (NF4, double quantization,
compute in `model.dtype`) and trains the adapter only. The engine serves the same 4-bit base by
default, so the gap compares like with like. `model.engine_quantized: false` serves the bf16 base;
the gap then also holds the quantization error.

Sampling uses `rollout.temperature` (1.0 by default) with `top_p=1.0` and `top_k=0`. Each request
has its own seed, the SHA-256 of `run_seed:step:index`.

## Sampling

What is generated, and in which order.

- **Over-request and long queue.** See the two step lifecycles above. `rollout.over_request: 1.0`,
  `rollout.long_queue: false` and `train.tail_fill: false` give the plain synchronous loop
  (`configs/pilot_sync.yaml`).
- **Straggler stop** (`rollout.straggler_stop`, off by default). When at least 75% of a group has
  finished and the answers left are all past 128 tokens, those answers are stopped, up to 5% of the
  engine's slots per step (TailRoll). A stopped answer's loss is masked after its last token. The
  count is `stopped_answers` in `steps.jsonl`.
- **Refill** (`rollout.refill`, DAPO dynamic sampling). A scored group with zero advantage is
  dropped and a new prompt is opened in its place, so the step trains on `prompts_per_step` groups
  with signal. At most `rollout.refill_max_groups` groups are dropped per step (default
  `2 * prompts_per_step`); after that, zero groups are kept as usual. With the long queue, refill
  prompts are new problems, not queued ones. Works in both modes. Dropped groups still update the
  selector and count in `reward_mean` and `zero_variance_share`; `dropped_zero_groups` and
  `refill_groups` are logged.
- **Training order** (`tasks/base.py` `TrainSampler`). Pass `e` over the data uses seeds
  `problem_seed + e * items_per_task + i`, so a second pass sees new problems. The (task, i) keys
  are shuffled per pass. The language of each problem is round-robin over the task's languages.
  The (task, seed) order does not depend on the language list.
- **Adaptive selector** (`tasks.selector: adaptive`). A bucket is (task, difficulty, language). The
  selector keeps a moving average (smoothing 0.1) of how often a bucket's groups have identical
  rewards, and keeps each problem with probability one minus that share, at least 0.1.
- **Curriculum** (`tasks.selector: curriculum`, settings in `tasks.curriculum`). Keeps the pass
  rates of a bucket's last `window` groups. With at least `min_groups` of them, a bucket whose mean
  is at least `easy` or at most `hard` is closed, then opened again after `readmit_after` steps
  with an empty window. At least one bucket stays open. With `promote: true`, a task whose pass
  rate over all its languages reaches `promote_at` moves one difficulty up, to the highest level
  the source can build; only tasks with `tasks.difficulty >= 1` are promoted. With
  `adaptive_weights`, open buckets also get the adaptive weight. Evaluation stays at
  `tasks.difficulty`.
- **Matched runs** (`tasks.matched: true`). Forces the selector off, so the problems depend only on
  the problem seed, the task list and `items_per_task`. Runs that differ only in language then see
  the same problems in the same order. Batches can still differ a little, because over-request
  depends on timing; `steps.jsonl` keeps the prompts of every step.

The selector and the curriculum see every scored group, also the dropped ones, and their state is
saved in checkpoints.

## Task sources

A task name, a seed, a language and a difficulty fully define a problem. Training seeds are
0..999,999,999; evaluation seeds start at 1,000,000,000. The sampler raises on an evaluation seed,
and on a task in `tasks.held_out_tasks` (never trained, in any language).

| `tasks.source` | Problems | Score |
|---|---|---|
| `rlvr_taskgen` (default) | The rlvr-taskgen package (a multilingual Reasoning Gym fork) | The task's own checker |
| `jsonl` | A fixed file, format in `tasks/jsonl.py` | 1.0 if equal to the gold answer after stripping spaces at both ends |
| `verifiers` | One single-turn [verifiers](https://github.com/PrimeIntellect-ai/verifiers) env | The env's rubric |

- **rlvr_taskgen.** `tasks.difficulty` (one value, or one per task): 0 is the task's default
  config, k is curriculum level k-1. `tasks.min_level` is the lowest template review level used.
  `scripts/check_difficulty.py` lists levels that fail to build.
- **jsonl.** Keys `task`, `seed`, `language`, `prompt`, `answer`; optional `difficulty` (0) and
  `system`. A duplicate (task, seed, language, difficulty) raises. The file must hold every
  training problem the sampler asks for and the eval seeds of every train and held-out task.
- **verifiers.** Written against verifiers commit `1f457da17a0408ef062f2c11576e67d2cd66126a`
  (v0.2.1 plus 6 commits, reports `0.2.2.dev6`), the one the OpenEuroLLM `prime-rl` fork pins.
  verifiers is MIT; each env has its own licence. It is an optional import, not a dependency.
  Training seed `s` is row `s mod n` of the env's dataset; eval seed `1e9 + k` is row `k` of its
  eval dataset, or of the last `tasks.verifiers.holdout` training rows when it has none. Training
  rows whose prompt is in the eval set are dropped. The reply is scored by the env's rubric as one
  assistant message (async reward functions work). Refused: multi-turn, tool and image envs,
  group-scored rubrics (`NotImplementedError`), a language other than `tasks.verifiers.language`,
  `tasks.difficulty` other than 0, and LLM-judge rubrics unless `tasks.verifiers.allow_judge`.
  `is_truncated` is always passed as False.

### Rewards

The reward pool is a process pool of `min(4, cpu_count)` workers on each machine. Each answer has a
timeout of `rewards.timeout_seconds` (5); a timeout or a checker error scores 0 and is counted.
Each worker builds its source once when the pool starts (`warm()`), before any answer is timed.

`rewards.guards` are applied in order (`rewards/guards.py`):

- `answer_tag`: score the text inside the last `<answer>...</answer>` tag (0 without a tag).
- `format_bonus`: add `rewards.format_bonus` (0.1) when the reply has exactly one opening and one
  closing tag and is under the token limit.
- `min_working`: pay out only if at least `rewards.min_working_chars` (50) non-space characters
  come before the first `<answer>`.
- `drop_truncated`: an answer that hit the token limit is left out of the loss.

The defaults reproduce the rlvr-taskgen multilingual pilot. The verifiers source refuses the first
three (the rubric scores the whole reply).

### Evaluation

Every `eval.every_steps` steps (50) and after the last step, the model is evaluated with greedy
decoding (`eval.max_new_tokens`, default `rollout.max_new_tokens`) on:

- `eval.seeds_per_task` eval seeds (100) of every training and held-out task, at
  `tasks.difficulty`, in `eval.languages` (default `tasks.languages`);
- each JSONL file in `eval.benchmarks` (eval only).

The score is that of the `<answer>` tag text when `answer_tag` is a guard, else of the whole
stripped reply; no other guard applies. Evaluation runs between steps, so one evaluation uses one
weight version; `eval.jsonl` records it as `weight_version` (the engine's version, which can be
behind the trainer's in carry-over mode). `eval.at_start` also evaluates the base model as step 0,
except on a resume. `turbo-rl eval <run_dir>` evaluates `final/` again (LoRA is merged into it) and
appends rows marked `rerun`.

## Checkpoints, resume and restarts

Every `cluster.checkpoint_every_steps` steps (50) the controller writes
`checkpoints/step_XXXXXXXX.pt`. It is a dict of named states: `trainer` (weights, optimizer, lr
schedule), `sampler` (position), `selector`, `scheduler` (long queue and open prompts), `rng`, the
step, the counters and the elapsed time. A loader skips names it does not know. The file is written
to a temporary name, fsynced and renamed, so a crash leaves the previous file whole.
`load_checkpoint` skips a file that does not load and takes the one before.
`cluster.keep_checkpoints` (1) sets how many are kept; `cluster.async_checkpoint` writes from a CPU
copy in a background thread.

`turbo-rl train <config> --resume <run_dir>` takes the run name and output dir from `<run_dir>`,
loads the newest good checkpoint, cuts `steps.jsonl` and `eval.jsonl` back to its step and goes on.
A strict run resumes exactly. A carry-over run does not: answers waiting in the buffer are not in
the checkpoint, and their prompts are generated again.

A lost worker (`WorkerLost`) stops the run. With `cluster.max_restarts` above 0, `train()` starts
all workers again and resumes from the last checkpoint, up to that many times. Each restart is
added to `restarts` in `summary.json` as `{"after_step", "error"}`. With no checkpoint yet, the run
starts again from step 0 with new log files.

The final model goes to `final/` (LoRA merged) when `run.save_final` is true and the run was not
stopped by `turbo-rl ctl ... stop`.

## Measurement

The profiler is always on. Engines report busy slots; trainers report forward and backward
intervals; a thread samples NVML utilisation and memory at 20 Hz. On several workers each one
profiles locally, and the controller merges the logs after correcting each clock by an offset
measured at start. NVML only says that a kernel was running, not that it did useful work.

| Metric | Definition |
|---|---|
| GPU time split | Share of time per GPU spent generating, training, syncing or idle |
| Slot fill | Mean busy decode slots over maximum slots, while generating |
| Bubble ratio | 1 minus total engine busy time over (engines x step duration), as in TailRoll |
| Step time | Wall-clock seconds per optimizer step |
| Time to target | Seconds until the 20-step mean training reward first reaches a value (`turbo-rl report --target`) |
| Zero-variance share | Share of groups where all answers scored the same (dropped groups included) |
| Lagged-token share | Share of trained tokens from an older weight version |
| Agreement gap | Mean absolute engine/trainer log-prob difference, in nats |
| GPU-hours | GPUs x wall-clock hours, start-up included |
| Trained tokens per second per GPU | In `summary.json` |
| Model FLOP/s, MFU | 2N FLOPs per generated token, 6N per trained token (4N with LoRA), N the parameter count, attention left out: a lower bound. MFU needs `logging.gpu_peak_tflops` |

Each `steps.jsonl` record also has `truncated_share`, `tail_filled_groups`, `stopped_answers`,
`dropped_zero_groups`, `refill_groups`, `cancelled_groups` and `stale_groups`. `summary.json` has
the run totals, `agreement_check_gap`, `reward_mean_last20`, the counters, `stopped_at_step`, the
seeds, the eval accuracy, `restarts`, the git commit, the NVML summary and the config.

`turbo-rl profile -- <command>` wraps any other command (a TRL run, for example) with the same NVML
sampler and wall clock, so baselines are measured with the same tool.

## Control API, logging and launchers

**Control API.** With `control.enabled: true` the controller serves a small HTTP API
(`control.py`) on `control.host` (127.0.0.1) and `control.port` (0: any free port). The address is
written to `<run_dir>/control.json`. Every request needs `TURBO_RL_TOKEN` as a bearer token; the
run refuses to start without it. `turbo-rl ctl <run_dir> <command>` sends one of `status`,
`pause`, `resume`, `checkpoint`, `stop` (checkpoint, then end the run) or `set key=value ...`.
`set` takes only the four keys in [CONFIG.md](CONFIG.md#keys-the-control-api-can-change).
Commands act between steps, never inside one, and each is logged to `control.jsonl`.

**Logging.** `steps.jsonl` and `eval.jsonl` are appended as each step and evaluation ends, so
`tail -f` follows a run. `loggers.py` mirrors them to Weights & Biases (`logging.wandb`),
TensorBoard (`logging.tensorboard`, under `<run_dir>/tensorboard`) and MLflow (`logging.mlflow`).
Each is an optional extra and fails at start if not installed. A resumed run continues the same
W&B run (id in `wandb_id.txt`) and MLflow run (id in `mlflow_id.txt`).

**Launchers** (`cluster.launcher`, `cluster/launcher.py`):

- `local` (default): workers on this machine, one per visible GPU.
- `ssh`: `cluster.hosts_file` lists one host per line (blank and `#` lines skipped). GPUs are
  counted with `nvidia-smi` over SSH. Workers start with `cd <same directory>` on each host, so the
  package and model must be at the same path. The controller binds `*:controller_port` and gives
  the workers an address of this machine that the hosts can reach. This machine's GPUs are used
  only if it is in the hosts file.
- `slurm`: run `turbo-rl train` inside an allocation. It reads the nodes with
  `scontrol show hostnames $SLURM_JOB_NODELIST` and starts one task per GPU with `srun`.
- `external`: starts nothing and waits for `cluster.workers` workers started by another tool
  (`turbo-rl worker --controller <host>:<port> --gpu <i>`).

**Token.** `local`, `ssh` and `slurm` make a random token per run and pass it to the workers (on
stdin for ssh, in the environment for slurm). `external` needs the same `TURBO_RL_TOKEN` on the
controller and every worker.

The DDP master is the first worker: on the controller's host, or at the first remote host's
address. With full fine-tuning, the gradient exchange is limited by the network; LoRA sends far
less.
