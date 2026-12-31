# Config reference

A run is configured by one YAML file, loaded by `turbo_rl.config.load_config` into the pydantic
model `Config` (`src/turbo_rl/config.py`). Every section is optional; a missing key takes its
default. An unknown key is an error, so a typo fails at load time.

To check a file without starting a run:

```bash
python -c "from turbo_rl.config import load_config; from turbo_rl.controller import check_implemented; check_implemented(load_config('my.yaml'))"
```

The run writes the full config, defaults filled in, to `<run_dir>/config.yaml`.

## Rules across keys

These are checked when the config loads (`config.py`):

- `model.quantize: nf4` needs `model.lora.enabled: true`, and `rollout.backend: vllm`.
- `rollout.over_request: null` becomes 1.25 in strict mode and 1.5 in carry-over mode.
- `rollout.refill_max_groups: null` becomes `2 * rollout.prompts_per_step`; it must be >= 0.
- `tasks.matched: true` sets `tasks.selector` to `off`.
- `tasks.selector: off` written without quotes loads as the YAML boolean `false`; it is read as
  `"off"`. Quoting it is still clearer.
- `tasks.source: verifiers` refuses the reward guards `answer_tag`, `format_bonus` and
  `min_working` (the env's rubric scores the whole reply). Use `rewards.guards: [drop_truncated]`.
- `tasks.curriculum`: `1 <= min_groups <= window` and `0 <= hard < easy <= 1`.
- `loss.correction`: `floor < cap` when both are set; `mode: mask` needs a cap or a floor.
- `loss.clip_low`, `loss.clip_high`, `loss.overlong_buffer`, `loss.length_penalty` and
  `loss.max_staleness` must be >= 0.
- `eval.every_steps`, `cluster.checkpoint_every_steps` and `rollout.temperature` must be above 0.
- `rollout.group_size` must be >= 2, `rollout.prompts_per_step` >= 1, and `rollout.over_request`
  >= 1 when set.
- `cluster.restart_wait_seconds` must be >= 0.
- `loss.overlong_buffer` must be below `rollout.max_new_tokens`.

These are checked when the run starts (`controller.check_implemented` and the components):

- `mode: carryover` needs `model.lora.enabled: true` or `train.carryover_drain: true`.
- `rollout.speculative_ngram_tokens` must be >= 0, and above 0 it needs `rollout.backend: vllm`.
- `cluster.keep_checkpoints >= 1` and `cluster.max_restarts >= 0`.
- `control.enabled: true` needs the token in the environment variable `TURBO_RL_TOKEN`.
- `logging.wandb`, `logging.tensorboard`, `logging.mlflow` and `logging.swanlab` need their package
  installed.
- `tasks.source: jsonl` needs `tasks.path`.
- `tasks.source: verifiers` needs `tasks.verifiers.env`, `tasks.difficulty: 0`, and
  `tasks.verifiers.allow_judge: true` for an env with an LLM judge.
- `tasks.curriculum.promote: true` needs at least one task with `tasks.difficulty >= 1`.
- `cluster.launcher: ssh` needs `cluster.hosts_file`; `ray` needs `cluster.workers` and the `ray`
  package; `kubernetes` needs `cluster.workers`, `cluster.pod_template` and the `kubectl` command;
  `external` needs `cluster.workers` and `TURBO_RL_TOKEN`; `skypilot` needs `TURBO_RL_TOKEN`, and
  `cluster.workers` outside a SkyPilot task.
- `model.quantize: nf4` needs a CUDA GPU.
- A task in `tasks.held_out_tasks` is never used for training.

## Keys

The tables below are generated from `config.py` by `scripts/gen_config_docs.py`. Do not edit
them by hand: change the comment in `config.py` (or the script's `MEANINGS`), then run

```bash
python scripts/gen_config_docs.py --write
```

`tests/test_config_docs.py` fails when the tables are out of date. "null" in the Default
column is YAML `null` (Python `None`).

<!-- BEGIN GENERATED: python scripts/gen_config_docs.py --write -->

### top level

| Key | Type | Default | Meaning |
|---|---|---|---|
| `mode` | `Literal["strict", "carryover"]` | `strict` | `strict`: generate, then train, then sync. `carryover`: train while generation goes on |

### run

| Key | Type | Default | Meaning |
|---|---|---|---|
| `run.name` | `str` | `example` | run directory name under `run.output_dir` |
| `run.seed` | `int` | `0` | run seed: request seeds, trainer init, and problems unless tasks.problem_seed |
| `run.steps` | `int` | `200` | number of optimizer steps |
| `run.output_dir` | `str` | `runs` | parent directory of the run directory |
| `run.save_final` | `bool` | `true` | write the trained model to `final/`; false for a speed run |

### model

| Key | Type | Default | Meaning |
|---|---|---|---|
| `model.name` | `str` | `Qwen/Qwen3-0.6B` | Hugging Face model id |
| `model.dtype` | `Literal["bf16", "fp16"]` | `bf16` | weights and compute dtype of engine and trainer |
| `model.revision` | `str \| None` | `null` | hub commit sha |
| `model.max_model_len` | `int \| None` | `null` | engine context length; None = model default |
| `model.gradient_checkpointing` | `bool` | `false` | recompute activations in backward to save memory |
| `model.thinking` | `bool` | `false` | chat template's thinking mode, where it has one |
| `model.quantize` | `Literal["none", "nf4"]` | `none` | QLoRA: trainer base in 4-bit NF4 (bitsandbytes, CUDA only), needs LoRA |
| `model.engine_quantized` | `bool` | `true` | with quantize: the engine also serves the 4-bit base; false serves the bf16/fp16 base |

### model.lora

| Key | Type | Default | Meaning |
|---|---|---|---|
| `model.lora.enabled` | `bool` | `false` | train a LoRA adapter instead of all weights |
| `model.lora.rank` | `int` | `32` | LoRA rank |
| `model.lora.alpha` | `int` | `64` | LoRA alpha |

### rollout

| Key | Type | Default | Meaning |
|---|---|---|---|
| `rollout.backend` | `Literal["vllm", "hf"]` | `vllm` | `vllm` (Linux, CUDA) or `hf` (plain transformers, also on CPU) |
| `rollout.group_size` | `int` | `8` | answers per prompt (GRPO group) |
| `rollout.prompts_per_step` | `int` | `32` | groups trained per step |
| `rollout.max_new_tokens` | `int` | `1024` | answer token limit |
| `rollout.temperature` | `float` | `1.0` | sampling temperature; the trainer divides logits by it too |
| `rollout.over_request` | `float \| None` | `null` | groups launched = ceil(prompts_per_step * this); None = 1.25 strict, 1.5 carryover |
| `rollout.long_queue` | `bool` | `true` | strict: cancelled prompts wait in a queue for a step of their own |
| `rollout.straggler_stop` | `bool` | `false` | stop the last slow answers of a nearly finished group |
| `rollout.engine_memory_fraction` | `float` | `0.45` | share of GPU memory given to vLLM |
| `rollout.speculative_ngram_tokens` | `int` | `0` | vLLM only: draft this many tokens by n-gram lookup in the request's own text; 0 = off |
| `rollout.refill` | `bool` | `false` | DAPO dynamic sampling: drop zero-advantage groups, launch new prompts |
| `rollout.refill_max_groups` | `int \| None` | `null` | most zero-advantage groups dropped per step; None = 2 * prompts_per_step |

### train

| Key | Type | Default | Meaning |
|---|---|---|---|
| `train.learning_rate` | `float` | `1e-06` | AdamW learning rate |
| `train.clip_epsilon` | `float` | `0.2` | PPO clip range (both sides unless loss.clip_low/high are set) |
| `train.tail_fill` | `bool` | `true` | strict: start training on finished groups while the last ones generate |
| `train.max_version_lag` | `int` | `1` | carryover: answers from weights more than this many versions old are dropped and their prompts requeued |
| `train.carryover_drain` | `bool` | `false` | carryover: running answers finish on the old weights before the new ones load |
| `train.is_weight_cap` | `float` | `2.0` | cap of the decoupled-loss weight for lagged answers (carryover) |
| `train.warmup_steps` | `int` | `0` | linear warm-up, then constant |
| `train.micro_batch` | `int \| None` | `null` | completions per forward; None = the whole step |
| `train.micro_batch_tokens` | `int \| None` | `null` | also cap a forward at rows x (longest prompt + longest answer) tokens; a longer row is alone |
| `train.max_grad_norm` | `float` | `1.0` | gradient norm clip |
| `train.train_zero_advantage` | `bool` | `false` | also forward and backward zero-advantage answers, as TRL does |

### loss

| Key | Type | Default | Meaning |
|---|---|---|---|
| `loss.mismatch` | `Literal["stop", "correct", "warn"]` | `stop` | when the start agreement check fails: `stop`, `correct` (importance weights), or `warn` |
| `loss.scale_rewards` | `Literal["group", "none"]` | `group` | none: r - group mean (Dr.GRPO) |
| `loss.aggregation` | `Literal["token", "sequence", "prompt", "fixed"]` | `token` | `token`, `sequence`, `prompt`, or `fixed` (Dr.GRPO) |
| `loss.objective` | `Literal["clip", "cispo", "sapo"]` | `clip` | `clip` (PPO), `cispo`, or `sapo` |
| `loss.clip_low` | `float \| None` | `null` | None = train.clip_epsilon; DAPO Clip-Higher: 0.2 / 0.28 |
| `loss.clip_high` | `float \| None` | `null` | upper clip; None = train.clip_epsilon |
| `loss.cispo_cap` | `float` | `5.0` | CISPO weight bound (TRL's default epsilon_high for cispo) |
| `loss.sapo_tau_pos` | `float` | `1.0` | SAPO temperature for positive advantages |
| `loss.sapo_tau_neg` | `float` | `1.05` | SAPO temperature for negative advantages |
| `loss.overlong_buffer` | `int` | `0` | DAPO overlong shaping over the last n tokens; 0 = off |
| `loss.overlong_penalty` | `float` | `1.0` | reward lost at the token limit |
| `loss.length_penalty` | `float` | `0.0` | reward lost per answer token, at most 1 (prime-rl `cost`) |
| `loss.max_staleness` | `int \| None` | `null` | carryover: answers more versions old leave the loss |

### loss.correction

| Key | Type | Default | Meaning |
|---|---|---|---|
| `loss.correction.level` | `Literal["token", "sequence"]` | `sequence` | `sequence`: one weight for the whole answer; `token`: per token |
| `loss.correction.mode` | `Literal["truncate", "mask"]` | `mask` | `truncate`: clamp w to [floor, cap] (TIS); `mask`: w = 0 outside (MIS) |
| `loss.correction.cap` | `float \| None` | `3.0` | upper bound of w |
| `loss.correction.floor` | `float \| None` | `null` | lower bound of w (IcePop: token, mask, floor 0.5, cap 5.0) |

### tasks

| Key | Type | Default | Meaning |
|---|---|---|---|
| `tasks.source` | `str` | `jsonl` | `jsonl`, `verifiers`, or your own class: `my_tasks.py:MyTasks` |
| `tasks.args` | `dict[str, Any]` | `{}` | arguments of your own class |
| `tasks.languages` | `list[str]` | `[en]` | [all] = every language the source has |
| `tasks.held_out_tasks` | `list[str]` | `[]` | tasks used only in evaluation, never in training |
| `tasks.train_tasks` | `list[str] \| None` | `null` | None = every task of the source except held-out |
| `tasks.items_per_task` | `int` | `1000` | problems per task per pass over the training set |
| `tasks.problem_seed` | `int \| None` | `null` | None = run.seed |
| `tasks.difficulty` | `int \| dict[str, int]` | `0` | one for all tasks or {task: d}; the source defines it |
| `tasks.path` | `str \| None` | `null` | jsonl: the training file |
| `tasks.matched` | `bool` | `false` | forces `selector: off`, so the problem order does not depend on answers |
| `tasks.selector` | `Literal["off", "adaptive", "curriculum"]` | `off` | `off`, `adaptive` (weights by solve share) or `curriculum` (pass-rate gates) |

### tasks.curriculum

| Key | Type | Default | Meaning |
|---|---|---|---|
| `tasks.curriculum.window` | `int` | `16` | last groups per bucket whose pass rates are averaged |
| `tasks.curriculum.min_groups` | `int` | `8` | groups in the window before a bucket is gated or a task promoted |
| `tasks.curriculum.easy` | `float` | `0.9` | gate a bucket whose average pass rate is at least this |
| `tasks.curriculum.hard` | `float` | `0.0` | gate a bucket whose average pass rate is at most this |
| `tasks.curriculum.readmit_after` | `int` | `20` | steps a gated bucket waits; then it runs again with a new window |
| `tasks.curriculum.pass_reward` | `float` | `1.0` | an answer passes when its reward is at least this |
| `tasks.curriculum.promote` | `bool` | `false` | raise a task's difficulty by one when solved (difficulty >= 1 only) |
| `tasks.curriculum.promote_at` | `float` | `0.8` | pass rate over all the task's languages that promotes |
| `tasks.curriculum.adaptive_weights` | `bool` | `true` | admitted buckets also get the adaptive selector's weight |

### tasks.verifiers

| Key | Type | Default | Meaning |
|---|---|---|---|
| `tasks.verifiers.env` | `str \| None` | `null` | env id for verifiers.load_environment, e.g. "dolci-ifeval-env" |
| `tasks.verifiers.args` | `dict[str, Any]` | `{}` | keyword arguments of the env's load_environment |
| `tasks.verifiers.task` | `str \| None` | `null` | task name in logs and results; None = the env id |
| `tasks.verifiers.language` | `str` | `en` | the language of the env's prompts |
| `tasks.verifiers.holdout` | `int` | `0` | no eval dataset: the last `holdout` training rows become the eval set |
| `tasks.verifiers.allow_judge` | `bool` | `false` | judge rubrics call a model for every answer (cost, provenance) |

### rewards

| Key | Type | Default | Meaning |
|---|---|---|---|
| `rewards.guards` | `list[str]` | `[answer_tag, format_bonus, min_working, drop_truncated]` | reward guards, applied in this order |
| `rewards.format_bonus` | `float` | `0.1` | reward added by the `format_bonus` guard |
| `rewards.min_working_chars` | `int` | `50` | `min_working`: shortest working text before the answer tag |
| `rewards.timeout_seconds` | `float` | `5` | checker timeout per answer; a timeout scores 0 |

### eval

| Key | Type | Default | Meaning |
|---|---|---|---|
| `eval.every_steps` | `int` | `50` | evaluate every this many steps, and after the last step |
| `eval.seeds_per_task` | `int` | `100` | eval problems per task and language |
| `eval.benchmarks` | `list[str]` | `[]` | JSONL files (tasks/jsonl.py format) |
| `eval.max_new_tokens` | `int \| None` | `null` | None = rollout.max_new_tokens |
| `eval.languages` | `list[str] \| None` | `null` | None = tasks.languages |
| `eval.at_start` | `bool` | `false` | also evaluate the base model (version 0) before the first step |

### check

| Key | Type | Default | Meaning |
|---|---|---|---|
| `check.agreement_samples` | `int` | `64` | answers in the start agreement check |
| `check.agreement_max_gap` | `float` | `0.02` | largest mean \|engine - trainer\| log-prob gap allowed |

### logging

| Key | Type | Default | Meaning |
|---|---|---|---|
| `logging.wandb` | `bool` | `false` | mirror steps.jsonl and eval.jsonl to W&B |
| `logging.wandb_project` | `str` | `turbo-rl` | W&B project |
| `logging.wandb_entity` | `str \| None` | `null` | W&B entity; None = your default |
| `logging.wandb_mode` | `Literal["online", "offline"]` | `online` | W&B mode |
| `logging.tensorboard` | `bool` | `false` | write event files under `<run_dir>/tensorboard` |
| `logging.mlflow` | `bool` | `false` | mirror steps.jsonl and eval.jsonl to MLflow |
| `logging.mlflow_tracking_uri` | `str \| None` | `null` | None = MLflow's own default |
| `logging.mlflow_experiment` | `str` | `turbo-rl` | MLflow experiment name |
| `logging.swanlab` | `bool` | `false` | mirror steps.jsonl and eval.jsonl to SwanLab |
| `logging.swanlab_project` | `str` | `turbo-rl` | SwanLab project |
| `logging.swanlab_workspace` | `str \| None` | `null` | SwanLab workspace; None = your default |
| `logging.swanlab_mode` | `Literal["online", "offline", "local"]` | `online` | SwanLab mode |
| `logging.gpu_peak_tflops` | `float \| None` | `null` | one GPU's dense peak TFLOP/s for model.dtype; adds `mfu` to summary.json |
| `logging.sample_groups` | `int` | `0` | answers of the first this many trained groups of each step go to samples.jsonl; 0 = off |
| `logging.sample_eval_problems` | `int` | `0` | the same for the first this many problems per task and language of each evaluation |
| `logging.sample_tokens` | `bool` | `false` | samples.jsonl also gets each answer's tokens and log-probs |

### cluster

| Key | Type | Default | Meaning |
|---|---|---|---|
| `cluster.launcher` | `Literal["local", "ssh", "slurm", "ray", "kubernetes", "external", "skypilot"]` | `local` | how workers start: `local`, `ssh`, `slurm`, `ray`, `kubernetes`, `external`, or `skypilot` |
| `cluster.hosts_file` | `str \| None` | `null` | ssh: file with one host per line (`#` lines skipped) |
| `cluster.workers` | `int \| None` | `null` | external, ray, kubernetes, skypilot: how many workers, one per GPU; skypilot: null = the task's GPUs |
| `cluster.controller_port` | `int` | `5555` | port workers connect to (cluster mode) |
| `cluster.controller_address` | `str \| None` | `null` | ray, kubernetes: the host name or address of this machine that workers connect to; null = found automatically |
| `cluster.pod_template` | `str \| None` | `null` | kubernetes: YAML file with a `kind: Pod`; its first container becomes the worker |
| `cluster.checkpoint_every_steps` | `int` | `50` | write a checkpoint every this many steps |
| `cluster.keep_checkpoints` | `int` | `1` | newest files kept; 2 or more lets a resume skip a damaged one |
| `cluster.async_checkpoint` | `bool` | `false` | copy the state to the CPU, write it in a thread |
| `cluster.checkpoint_url` | `str \| None` | `null` | also copy checkpoints under this address, for example s3://bucket/runs or gs://bucket/runs |
| `cluster.max_restarts` | `int` | `0` | times the workers are relaunched from the last checkpoint when one is lost |
| `cluster.restart_wait_seconds` | `float` | `0` | after a lost worker, keep trying to start the workers for this many seconds; 0 = one try |

### control

| Key | Type | Default | Meaning |
|---|---|---|---|
| `control.enabled` | `bool` | `false` | start the HTTP control endpoint (needs TURBO_RL_TOKEN) |
| `control.host` | `str` | `127.0.0.1` | address the endpoint binds |
| `control.port` | `int` | `0` | 0 = any free port; the port taken is written to `<run_dir>/control.json` |

<!-- END GENERATED -->

## Keys the control API can change

`turbo-rl ctl <run_dir> set key=value` accepts only these (`control.py`):

| Key | Accepted values |
|---|---|
| `train.learning_rate` | float > 0 |
| `eval.every_steps` | int >= 1 |
| `cluster.checkpoint_every_steps` | int >= 1 |
| `run.steps` | int >= 1 |

A new learning rate is kept in the checkpoint. The other three are not: give them in the config
when you resume.
