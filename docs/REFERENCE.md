# Reference

Names below are checked against `src/turbo_rl/config.py`, `src/turbo_rl/cli.py` and `configs/`.
The config models reject unknown keys.

## Commands

| Command | What |
|---|---|
| `turbo-rl train <config.yaml> [--resume <run_dir>]` | Train on all visible GPUs. `--resume` continues from the last checkpoint. |
| `turbo-rl eval <run_dir>` | Re-run evaluation of a saved run (loads `<run_dir>/final`); appends to `eval.jsonl`. |
| `turbo-rl worker --controller <host:port> --gpu <index>` | Run one worker (started by the launcher; reads `TURBO_RL_TOKEN`). |
| `turbo-rl report <run_dir> [...] [--target <reward>]` | Print a summary table of one or more runs. |
| `turbo-rl profile [--name N] [--output-dir D] -- <command>` | Run any command with NVML sampling and a wall clock. |

Make targets: `make install`, `make test`, `make lint`, `make report`.

## Config

One YAML file per run. Defaults below. Pilot configs in `configs/` override model, steps and
hyperparameters.

| Section | Key (default) |
|---|---|
| `run` | `name` (example), `seed` (0), `steps` (200), `output_dir` (runs), `save_final` (true; false = speed run, the model is not written) |
| `model` | `name` (Qwen/Qwen3-0.6B), `dtype` (bf16 or fp16), `lora.enabled` (false), `lora.rank` (32), `lora.alpha` (64), `revision` (hub commit sha), `max_model_len`, `gradient_checkpointing` (false), `thinking` (false) |
| `mode` | `strict` (default) or `carryover` |
| `rollout` | `backend` (vllm or hf), `group_size` (8), `prompts_per_step` (32), `max_new_tokens` (1024), `temperature` (1.0), `over_request` (1.25 strict, 1.5 carryover), `long_queue` (true), `straggler_stop` (false), `engine_memory_fraction` (0.45) |
| `train` | `learning_rate` (1e-6), `clip_epsilon` (0.2), `tail_fill` (true), `max_version_lag` (1, carry-over only), `is_weight_cap` (2.0), `warmup_steps` (0), `micro_batch` (whole step), `max_grad_norm` (1.0) |
| `tasks` | `source` (rlvr_taskgen or jsonl), `languages` ([en, it, de]; `[all]` = every language of the source), `held_out_tasks` ([]), `train_tasks` (all except held-out), `items_per_task` (1000), `problem_seed` (run.seed), `min_level` (2, rlvr_taskgen review level), `path` (jsonl training file), `matched` (false), `selector` (off or adaptive; quote `"off"` in YAML) |
| `rewards` | `guards` ([answer_tag, format_bonus, min_working, drop_truncated]), `format_bonus` (0.1), `min_working_chars` (50), `timeout_seconds` (5) |
| `eval` | `every_steps` (50), `seeds_per_task` (100), `benchmarks` ([] JSONL files), `max_new_tokens` (rollout value), `languages` (tasks.languages) |
| `check` | `agreement_samples` (64), `agreement_max_gap` (0.02) |
| `logging` | `wandb` (false). `true` raises `NotImplementedError`. |
| `cluster` | `launcher` (local, ssh or slurm), `hosts_file` (ssh: one host per line), `controller_port` (5555), `checkpoint_every_steps` (50) |

`tasks.matched: true` forces `tasks.selector` to `off`. Carry-over needs `model.lora.enabled`.

Configs in `configs/`:

| File | What |
|---|---|
| `pilot_sync.yaml` | Plain synchronous loop (ablation rung 1) |
| `pilot_strict.yaml` | Strict mode, all mechanisms at default |
| `pilot_carryover.yaml` | Carry-over mode, LoRA rank 32 |
| `big_carryover.yaml` | Qwen3-4B, thinking mode, 2,048-token answers (speed comparison with TRL; `scripts/train_trl.py` reads it too) |
| `pilot_baseline.md` | Exact command of arm A (the pilot's TRL run) |

## Output files

Under `runs/<name>/` (`run.output_dir`):

| File | What |
|---|---|
| `config.yaml` | The config of the run |
| `steps.jsonl` | One record per step (step time, reward mean, slot fill, zero-variance share, lagged-token share, agreement gap, ...) |
| `gpu.jsonl` | NVML samples |
| `eval.jsonl` | Evaluation results per split and language |
| `summary.json` | Run summary (wall clock, GPU-hours, GPU time split, tokens per second, last-20 reward, agreement check gap, eval accuracy) |
| `events.jsonl`, `worker_<rank>.jsonl` | Event logs (multi-GPU runs) |
| `checkpoints/step_<n>.pt` | Latest checkpoint |
| `final/` | The trained model (unless `run.save_final: false`) |

`turbo-rl profile` writes only `gpu.jsonl` and `summary.json`.

## Repository layout

    src/turbo_rl/
      cli.py  config.py  controller.py  scheduler.py  buffer.py  selector.py  eval.py
      engine/      base.py (Engine protocol)  hf.py  vllm.py  prompting.py
      trainer/     loss.py (GRPO, decoupled objective)  ddp.py
      tasks/       base.py (Problem, TaskSource, seed splits)  rlvr_taskgen.py  jsonl.py
      rewards/     guards.py  pool.py
      profiler/    events.py  nvml.py  summary.py
      cluster/     launcher.py  transport.py  worker.py  checkpoint.py
    scripts/       modal_run.py (one arm on Modal, paid)  train_trl.py (TRL baseline)  compare_efficiency.py
    experiments/   see experiments/README.md
    tests/         CPU tests; test_gpu.py and test_vllm_real.py need a GPU and vLLM

## Stack

Python 3.11 or later, `uv`, Apache-2.0. Required: torch, transformers, peft, pydantic, pyyaml,
pynvml, typer, pyzmq, msgpack, vllm (Linux only, pinned in `pyproject.toml`). Extras: `tasks`
(rlvr-taskgen, from a checkout), `wandb`, `report` (matplotlib), `trl` (baseline), `dev` (pytest, ruff).

## Tests

- Seed splits: the sampler raises on an evaluation seed and on a held-out task.
- Reward guards on hand-written replies.
- Loss: fresh-data loss against TRL's GRPO loss.
- Scheduler with a fake engine: every prompt trained on once, none dropped.
- Profiler: the time shares sum to 100%.
- Multi-machine: simulated two-machine run over TCP loopback; resume test.
- GPU (`tests/test_gpu.py`, Modal, paid): five steps of the pilot model with the agreement check, and the throughput cost of serving two LoRA adapters.
