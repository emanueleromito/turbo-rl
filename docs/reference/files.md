# Run files

A run writes to `<run.output_dir>/<run.name>/`. The `.jsonl` files have one JSON object per line and
grow while the run goes on.

A new run (without `--resume`, or with `--resume auto` and no checkpoint file) in a directory that
was used before empties or deletes the earlier run's records, checkpoints, W&B, MLflow and SwanLab
ids, `logged_steps.json` and `summary.json`. The earlier `final/` stays until the new run saves its own,
which replaces the whole folder.

| File | Written |
|---|---|
| `config.yaml` | At the start: the full config, defaults filled in |
| [`steps.jsonl`](#stepsjsonl) | After every step |
| [`eval.jsonl`](#evaljsonl) | After every evaluation |
| [`samples.jsonl`](#samplesjsonl) | With `logging.sample_groups` or `logging.sample_eval_problems`: after every step or evaluation |
| [`gpu.jsonl`](#gpujsonl) | All the time, 20 times a second |
| [`events.jsonl`](#eventsjsonl) | At the end, only when the run uses workers (several GPUs, or a launcher other than `local`) |
| [`summary.json`](#summaryjson) | At the end |
| `checkpoints/step_XXXXXXXX.pt` | Every `cluster.checkpoint_every_steps` steps |
| `final/` | At the end, if `run.save_final` is true: model and tokenizer. With [LoRA](../guides/lora.md) also `adapter/`; with QLoRA `adapter/` and tokenizer only |
| `control.json` | While a run with `control.enabled` is going: its [address](http.md) |
| [`control.jsonl`](#controljsonl) | For every control command that took effect |
| `tensorboard/` | With `logging.tensorboard` |
| `swanlab/` | With `logging.swanlab`: SwanLab's own files |
| `wandb_id.txt`, `mlflow_id.txt`, `swanlab_id.txt` | With W&B, MLflow or SwanLab: the id a resumed run continues |
| `logged_steps.json` | With W&B, MLflow, SwanLab or TensorBoard: the last step and eval step sent to them, so a restarted or resumed run does not send them again |

## steps.jsonl

| Field | Meaning |
|---|---|
| `step` | Step number, from 1 |
| `reward_mean` | Mean reward of all scored answers, groups dropped by refill included |
| `zero_variance_share` | Share of groups whose answers all got the same reward |
| `truncated_share` | Share of answers cut off at the token limit |
| `completion_tokens_mean` | Mean answer length in tokens |
| `lagged_token_share` | Share of trained tokens that came from older weights |
| `entropy_mean` | Minus the mean of the engine's log-probs over all sampled tokens of the step, groups dropped by refill included, in nats. A sample estimate of the per-token entropy at `rollout.temperature`, from the weights that generated each answer. Empty if there were no tokens |
| `loss` | The loss |
| `grad_norm` | Gradient norm before clipping. Empty if the step was skipped |
| `lr` | Learning rate used |
| `skipped_step` | fp16 only: the gradients overflowed and the weights did not change |
| `trained_tokens` | Tokens counted in the loss |
| `forwarded_rollouts` | Answers that went through the trainer. Those with zero advantage do not |
| `agreement_gap` | Mean engine/trainer log-prob difference on fresh answers, in nats. Empty if there were none |
| `mismatch_kl/0`, `/1`, `/2-3`, `/4-7`, `/8+` | Mismatch KL of answers this many weight versions old |
| `is_weight_mean`, `is_masked_share` | With `loss.mismatch: correct`: mean importance weight, and share of tokens given weight 0 |
| `stale_masked_tokens` | With `loss.max_staleness`: tokens left out for being too old |
| `weight_version` | Trainer version before the update |
| `cancelled_groups` | Strict mode: groups not finished when the step closed. Their prompts run later |
| `stale_groups` | Carry-over mode: groups too old to train on. Their prompts run again |
| `tail_filled_groups` | Groups trained on before the last one was scored |
| `stopped_answers` | Answers cut by the straggler stop |
| `dropped_zero_groups` | Groups dropped by refill |
| `refill_groups` | Groups started in their place |
| `queued_prompts` | Prompts waiting in the queue |
| `prompts` | The problems trained on, as `[task, seed, language]` |
| `reward_timeouts`, `reward_errors` | Answers whose scoring timed out or raised an error, since the start |
| `step_time_s` | Duration of the step in seconds |
| `shares_pct` | Per GPU, the percent of the step spent in `generate`, `train`, `sync` and `idle` |
| `slot_fill` | Share of decode slots in use while generating |
| `bubble_ratio` | Share of the step in which the engines had nothing to decode |
| `tokens`, `tokens_per_s` | Tokens of the answers trained on, in total and per second |

## eval.jsonl

One line per split, task and language.

| Field | Meaning |
|---|---|
| `step` | Step it ran after. 0 is the model before training |
| `weight_version` | The weights that were evaluated |
| `split` | `train_tasks`, `held_out`, or `benchmark:<file name>` |
| `task`, `language` | What was evaluated |
| `n` | Number of problems |
| `accuracy` | Mean score |
| `rerun` | `true` for lines added by `turbo-rl eval` |

## samples.jsonl

One line per answer, to read what the model wrote. Both keys below are 0 (off) by default.

- `logging.sample_groups: N`: every answer of the first N groups trained on in each step. Groups
  dropped by refill are not among them.
- `logging.sample_eval_problems: N`: the answers to the first N problems per split, task and
  language of each evaluation during the run. `turbo-rl eval` adds none.

A resumed run drops the lines after its checkpoint and writes them again. The file holds the full
answer texts, so it grows with N and the number of steps.

| Field | Meaning |
|---|---|
| `step` | As in `steps.jsonl` or `eval.jsonl` |
| `split` | Empty for a training answer, else the `split` of `eval.jsonl` |
| `task`, `seed`, `language` | The problem |
| `text` | The answer |
| `task_reward` | The checker's score before the reward guards. Empty if the answer was not scored (cut by the straggler stop) |
| `reward` | The reward after the guards. In evaluation no guards apply: the same as `task_reward` |
| `tokens` | Answer length in tokens |
| `finish_reason` | `stop`, `length` (token limit) or `cancelled` |
| `weight_version` | The weights that generated the answer |
| `token_texts` | Only with `logging.sample_tokens`: the text of each sampled token |
| `logprobs` | Only with `logging.sample_tokens`: the log-prob of each token, rounded to 4 decimals |

`logging.sample_tokens: true` adds the last two fields to training and evaluation lines. Both lists
have `tokens` entries. Each token is decoded on its own, with special tokens kept, so an end token
is visible. A character split over several tokens shows as replacement characters.

The log-probs are the engine's values, not the trainer's. On training lines they are taken at the
sampling temperature (`rollout.temperature`). Evaluation answers are decoded greedily, and the
temperature behind their log-probs depends on the engine: `hf` divides the logits by
`rollout.temperature`; `vllm` is sent temperature 0, and whether its values are then divided by
`rollout.temperature` is not measured. With a temperature other than 1.0, do not compare
evaluation log-probs with training ones.

## summary.json

| Field | Meaning |
|---|---|
| `source` | `turbo_rl` for a run, `nvml_only` for `turbo-rl profile` |
| `steps`, `wall_clock_s` | Steps run, and seconds from start to end |
| `gpu_hours` | GPUs times hours, start-up included |
| `step_time_mean_s` | Mean step time |
| `gpu_time_split_pct` | `generate`, `train`, `sync` and `idle` over the whole run, in percent |
| `slot_fill_mean`, `bubble_ratio_mean` | Means over the steps |
| `tokens_per_s`, `tokens_per_s_per_gpu` | Trained tokens per second |
| `model_params`, `model_tflops_per_s_per_gpu`, `mfu` | [Model FLOP/s and MFU](metrics.md) |
| `package_versions`, `git_commit` | What the run was made with |
| `startup_s` | Seconds before the first step |
| `agreement_check_gap` | The gap measured before the first update |
| `reward_mean_last20` | Mean reward of the last 20 steps |
| `reward_timeouts`, `reward_errors` | Totals |
| `stopped_at_step` | The step at which `ctl stop` ended the run, else empty |
| `problem_seed`, `train_tasks`, `seeds` | Which problems were used |
| `eval_accuracy` | Accuracy per split, for each evaluated step |
| `restarts` | One `{"after_step", "error"}` per automatic restart |
| `nvml_*` | Utilisation and peak memory from the GPU samples |
| `config` | The full config |

`turbo-rl profile` writes a shorter one: `command`, `exit_code`, `wall_clock_s`, `gpu_hours`,
`package_versions` and the `nvml_*` fields.

## gpu.jsonl

`t` (seconds since the start), `gpu`, `util_pct`, `mem_used_mb`, `mem_total_mb`.

## events.jsonl

Two kinds of line, with times in seconds on the controller's clock:

- An interval: `gpu`, `kind` (`generate`, `train` or `sync`), `start`, `end`.
- A slot sample: `gpu`, `kind` (`slots`), `t`, `busy`, `max_slots`.

## control.jsonl

`time` (Unix time), `step`, `command`, `body` (the changes, for `set`).
