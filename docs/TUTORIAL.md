# Tutorial

Recipes, from a first CPU run to several machines. Each recipe gives the config keys it changes;
everything else keeps its default ([CONFIG.md](CONFIG.md)). How the parts work is in
[ARCHITECTURE.md](ARCHITECTURE.md).

To check a config without training, load it the way `turbo-rl train` does:

    python -c "from turbo_rl.config import load_config; from turbo_rl.controller import check_implemented; check_implemented(load_config('configs/my_run.yaml'))"

## Install

    make install                       # Python 3.12 venv in .venv, package with dev tools
    uv pip install -e ../rlvr-taskgen  # the default task source, from a checkout next to this one

vLLM, the fast engine, installs on Linux only. Without it, use `rollout.backend: hf` (plain
transformers). It is slow, but it runs on the CPU. Optional extras: `.[wandb]`,
`.[tensorboard]`, `.[mlflow]`, `.[report]`, `.[trl]`.

## A first run on the CPU

This run needs no GPU and no rlvr-taskgen. It uses a small JSONL file of additions. First, write
the file:

```python
import json
EVAL = 1_000_000_000
with open("add.jsonl", "w", encoding="utf-8") as f:
    for task in ("add", "add_heldout"):
        for seed in list(range(200)) + [EVAL + k for k in range(10)]:
            a, b = seed % 97, seed % 89
            f.write(json.dumps({"task": task, "seed": seed, "language": "en",
                                "prompt": f"What is {a} + {b}?", "answer": str(a + b),
                                "system": "Think briefly, then give the result in <answer></answer>."}) + "\n")
```

Then the config, `configs/cpu_first.yaml`:

```yaml
run: {name: cpu-first, steps: 4, save_final: false}
model: {name: Qwen/Qwen3-0.6B-Base}
rollout: {backend: hf, group_size: 4, prompts_per_step: 2, max_new_tokens: 64,
          over_request: 1.0, long_queue: false}
train: {learning_rate: 1.0e-6, tail_fill: false}
tasks: {source: jsonl, path: add.jsonl, languages: [en], held_out_tasks: [add_heldout],
        items_per_task: 100, problem_seed: 0}
rewards: {min_working_chars: 0}
eval: {every_steps: 2, seeds_per_task: 10, max_new_tokens: 64}
check: {agreement_samples: 8}
```

Run it:

    turbo-rl train configs/cpu_first.yaml

The model is downloaded from the Hugging Face Hub (about 1.2 GB; set `model.revision` to a commit
sha to pin it). How long a CPU step takes has not been measured. The tests use a tiny random
model instead (`tests/test_controller.py`, function `_config`), which is the fastest way to see
the whole loop.

What the file must hold:

- **Training seeds.** Pass `e` over the data uses seeds `problem_seed + e * items_per_task` to
  `problem_seed + (e + 1) * items_per_task - 1`. A second pass uses new seeds; it does not repeat
  the first. So the file needs enough seeds for every pass the run makes. Over-request and refill
  use more problems than `steps * prompts_per_step`. Missing rows raise an error.
- **Languages.** Each problem's language is chosen round-robin from the task's languages, so
  give every seed in every language listed in `tasks.languages`.
- **Eval seeds.** `1_000_000_000 + k`, for `k < eval.seeds_per_task`, for every training task
  and every held-out task.
- **Score.** 1.0 if the answer equals the gold answer after stripping spaces at both ends. With
  the `answer_tag` guard (on by default) the answer is the text in the last `<answer>` tag, so
  the prompt or the system message must ask for that tag.

The run writes into `runs/<run.name>/`:

| File | What it holds |
|---|---|
| `config.yaml` | The full config, defaults filled in |
| `steps.jsonl` | One record per step: reward, step time, GPU time split, slot fill, staleness, counters |
| `eval.jsonl` | Accuracy per task and language at each evaluation |
| `gpu.jsonl` | NVML samples (none on the CPU) |
| `events.jsonl` | When each GPU started and stopped generating, training and syncing |
| `summary.json` | Run totals, seeds, versions, agreement check, restarts |
| `checkpoints/` | Training state every `cluster.checkpoint_every_steps` steps |
| `control.jsonl` | Commands from `turbo-rl ctl` |
| `final/` | Trained model and tokenizer, if `run.save_final` is true |

Before the first update the run compares engine and trainer log-probs (see "Agreement" below).

## Read the results

    turbo-rl report runs/run_a runs/run_b
    turbo-rl report runs/run_a --target 0.6

One tab-separated row per run: step time, GPU-hours, GPU time split, slot fill, tokens per
second, mean reward of the last 20 steps, last evaluation. `--target` adds the seconds until the
20-step mean training reward first reached that value.

    turbo-rl eval runs/run_a

This evaluates `final/` again and appends rows marked `rerun: true` to `eval.jsonl`. It needs a
run with `run.save_final: true`.

## A GPU run on Modal

`scripts/modal_run.py` runs fixed arms on Modal. **Every call costs money.** Each arm has a
timeout that caps the cost (`TIMEOUTS` in the script). Use `--detach`, so the run goes on if your
local process dies:

    modal run --detach scripts/modal_run.py --arm B --seed 1       # strict, Qwen3-0.6B, 1 L4
    modal run --detach scripts/modal_run.py --arm C --seed 1       # carry-over
    modal run --detach scripts/modal_run.py --arm B --steps 50     # speed only, no evals
    modal volume get turbo-rl-runs /runs/armB-s1 _local/modal_runs

The Qwen3-4B arms need the model on the volume first (`--arm big-download`, CPU only). They are
capped at 15 steps and 2 GPUs. The script's docstring lists every arm.

On your own Linux GPU machine, start from `configs/pilot_strict.yaml`, copy it, lower
`run.steps`, and run `turbo-rl train`. The run uses every GPU it can see.

## Agreement between engine and trainer

If the gap is above `check.agreement_max_gap`, the run stops before the first update and prints
the gap. Things to try:

- `model.dtype: fp16`. The only note on bf16 vs fp16 is a comment in
  `configs/big_carryover.yaml`; it has not been measured with a script.
- `loss.mismatch: correct`: go on, and weight the loss by the engine/trainer ratio.
- `loss.mismatch: warn`: go on, without correction.
- A higher `check.agreement_max_gap`. You then train with a known mismatch, so do it on purpose.

## LoRA or full fine-tuning

```yaml
model:
  lora: {enabled: true, rank: 32, alpha: 64}
```

Without `lora`, all weights are trained. LoRA sends only adapter gradients between GPUs and
syncs only the adapter into the engine. The final model in `final/` has the adapter merged.

### QLoRA

```yaml
model:
  quantize: nf4
  lora: {enabled: true}
```

This needs `bitsandbytes`, a CUDA GPU and the vLLM engine. The engine serves the same 4-bit base.
With `model.engine_quantized: false` it serves the bf16 base: more memory, and the gap then
includes the quantization error. The QLoRA gap has not been measured.

## Carry-over mode

```yaml
mode: carryover
model:
  lora: {enabled: true}
train: {max_version_lag: 1}
```

Answers that are still decoding when a step closes join a later step, instead of being
cancelled. Use it when a few long answers dominate the step time. For full fine-tuning add
`train.carryover_drain: true`: the engine then serves one weight version at a time. Logged per
step: `lagged_token_share`, `stale_groups` and `mismatch_kl/<lag>`.

## Loss variants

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

## Refill and curriculum

Groups where all answers got the same reward carry no signal and are skipped. When most groups
are like that, the tasks are too easy or too hard for the model.

```yaml
rollout: {refill: true}         # replace zero-signal groups with new prompts
tasks: {selector: adaptive}     # sample buckets with no signal less often
```

```yaml
tasks:
  source: rlvr_taskgen
  difficulty: 1                 # promote needs difficulty >= 1
  selector: curriculum
  curriculum: {easy: 0.9, hard: 0.0, promote: true, promote_at: 0.8}
```

The curriculum closes buckets that are almost always solved or never solved, opens them again
after `readmit_after` steps, and with `promote` moves solved tasks one level up. Evaluation stays
at `tasks.difficulty`. `tasks.matched: true` turns all selectors off; use it for runs that must
see the same problems.

## Train on a verifiers env

The source is a single-turn [verifiers](https://github.com/PrimeIntellect-ai/verifiers) env, the
kind `prime-rl` uses. Install verifiers and the env package yourself; they are not turbo-rl
dependencies. The code is written against verifiers commit `1f457da1`.

```yaml
tasks:
  source: verifiers
  languages: [en]            # must hold tasks.verifiers.language
  verifiers:
    env: dolci-ifeval-env    # the name load_environment takes
    args: {num_eval_examples: 200}
    language: en
rewards:
  guards: [drop_truncated]
```

- The prompt and system prompt come from the env. Its rubric scores the whole reply, so the
  `answer_tag`, `format_bonus` and `min_working` guards are refused.
- Evaluation uses the env's eval dataset. If it has none, `holdout` keeps the last training rows
  for evaluation.
- Envs whose eval set comes from the training split (such as `dolci-ifeval-env`) need
  `num_eval_examples`. Otherwise every training row is dropped as an eval row.
- Multi-turn, tool and image envs are refused.
- Envs with an LLM judge are refused unless `tasks.verifiers.allow_judge: true`. Every answer
  then costs one paid API call (and may need a larger `rewards.timeout_seconds`), and the judge's
  output becomes training signal. Check the judge model's licence and terms, and record which
  model judged.

`tests/test_verifiers_env.py` uses a fake verifiers module. `tests/test_verifiers_real.py` uses
the real one and is skipped when it is not installed.

## Several machines

On one machine there is nothing to set: with more than one visible GPU, the run starts one worker
per GPU. `rollout.prompts_per_step` is the global batch.

**SSH.**

```yaml
cluster:
  launcher: ssh
  hosts_file: hosts.txt       # one host per line; blank lines and # comments are skipped
  controller_port: 5555
```

Each host needs passwordless SSH, the repository at the same path with the same Python, and a
route back to this machine on `controller_port`. Workers start in the same directory as the
controller. This machine trains only if it is in the hosts file.

**Slurm.** Set `cluster.launcher: slurm` and run `turbo-rl train` inside the allocation, from a
batch script. It reads the node list and starts one worker per GPU with `srun`.

**External** (Modal, Kubernetes, anything that starts the machines itself):

```yaml
cluster:
  launcher: external
  workers: 16                 # total GPUs
```

Put the same secret in `TURBO_RL_TOKEN` on every machine. Run `turbo-rl train` on one machine and,
on every machine, once per GPU:

    turbo-rl worker --controller <host>:<port> --gpu <i>

`scripts/modal_run.py --arm two-machines` does this on 2 x 8 H100 (costs money). It has not been
run yet.

## Resume and restarts

    turbo-rl train configs/my_run.yaml --resume runs/my_run

The run goes on from its newest good checkpoint. The logs are cut back to that step, so they read
as if the run never stopped. A strict run trains on the same problems as one that never stopped;
a carry-over run regenerates the answers that were waiting in its buffer.

```yaml
cluster:
  checkpoint_every_steps: 25
  keep_checkpoints: 2         # a damaged newest file is skipped
  max_restarts: 2             # restart lost workers and resume, up to 2 times
```

## Control a running run

```bash
export TURBO_RL_TOKEN=$(python -c "import secrets; print(secrets.token_hex(16))")
```

```yaml
control: {enabled: true}
```

Then, from another shell with the same token:

    turbo-rl ctl runs/my_run status
    turbo-rl ctl runs/my_run pause
    turbo-rl ctl runs/my_run resume
    turbo-rl ctl runs/my_run set train.learning_rate=5e-6 eval.every_steps=25
    turbo-rl ctl runs/my_run checkpoint
    turbo-rl ctl runs/my_run stop

Commands act between steps. `stop` writes a checkpoint and ends the run without `final/`;
`--resume` goes on from there. A changed learning rate is kept in the checkpoint. The other keys
are not, so put them in the config when you resume.

## Logging backends

```yaml
logging:
  wandb: true                 # needs .[wandb]
  wandb_project: turbo-rl
  tensorboard: true           # needs .[tensorboard]; files under <run_dir>/tensorboard
  mlflow: true                # needs .[mlflow]
  gpu_peak_tflops: 312        # optional: your GPU's peak, to log MFU
```

The value 312 above is only an example; use your GPU's datasheet number for its dtype. A resumed
run continues the same W&B and MLflow runs.

## Profiling and the TRL comparison

`turbo-rl profile` wraps any command with the same NVML sampler and wall clock that turbo-rl uses:

    turbo-rl profile --name trl_run -- python scripts/train_trl.py configs/my_run.yaml \
        --model /path/to/model/snapshot --out runs/trl_run/train

It writes `gpu.jsonl` and `summary.json` under `runs/<name>/`. `scripts/train_trl.py` runs TRL's
GRPO with the model, answer length, thinking mode and LoRA settings of a turbo-rl config.
`--baseline` picks the TRL setting:

- `colocate` (default);
- `sleep`: adds vLLM sleep mode;
- `dapo`: rows with zero advantage are not forwarded;
- `async`: `AsyncGRPOTrainer`, against a vLLM server started with `--serve` on another GPU
  (`--server-url`).

The script's docstring lists how each differs from turbo-rl. Then compare:

    python scripts/compare_efficiency.py runs/turbo_run runs/trl_run \
        --usd-per-gpu-hour 3.20 --trl-config configs/my_run.yaml

The price is required; 3.20 is only an example. The script prints a table, a JSON line and its
SHA-256. On Modal the TRL arms are `big-trl`, `big-trl-sleep`, `big-trl-dapo` and
`big-trl-async --gpus 2`. Only `big-trl` (colocate) has been run so far.
