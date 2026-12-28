# First run

## On your GPUs

```bash
turbo-rl train configs/strict.yaml
```

This trains Qwen3-0.6B on small arithmetic problems (`examples/arithmetic.py`) and downloads the
model from the Hugging Face Hub the first time. It uses every GPU it can see, on a workstation or
a cloud machine. To use only some of them:

```bash
CUDA_VISIBLE_DEVICES=0,1 turbo-rl train configs/strict.yaml
```

Then copy the config and change it:

- `model.name`: any causal language model that vLLM and transformers both support, and that fits on
  one GPU next to its trainer.
- `tasks`: [your own tasks](tasks.md).
- `rollout.engine_memory_fraction`: the share of GPU memory vLLM takes. Lower it if training runs
  out of memory.
- `run.steps`, `rollout.prompts_per_step`, `rollout.group_size`: how long and how wide to train.

If your cloud machine can be stopped at any time, put `run.output_dir` on a disk that survives and
[resume](resume.md) from the last checkpoint. For more than one machine, see
[Several machines](multi-machine.md).

## Without a GPU

This checks that everything works, on any system. Save it as `configs/cpu.yaml`:

```yaml
run: {name: cpu, steps: 4, save_final: false}
model: {name: Qwen/Qwen3-0.6B-Base}
rollout: {backend: hf, group_size: 4, prompts_per_step: 2, max_new_tokens: 64,
          over_request: 1.0, long_queue: false}
train: {tail_fill: false}
tasks: {source: "examples/arithmetic.py:Arithmetic", held_out_tasks: [subtract]}
rewards: {min_working_chars: 0}
eval: {every_steps: 4, seeds_per_task: 2, max_new_tokens: 64}
check: {agreement_samples: 8}
```

```bash
turbo-rl train configs/cpu.yaml
```

## What a run writes

A run writes into `runs/<run.name>/`:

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

Before the first update the run compares engine and trainer log-probs (see [Engine/trainer agreement](agreement.md)).

## Read the numbers

```bash
turbo-rl report runs/run_a runs/run_b
turbo-rl report runs/run_a --target 0.6
```

One tab-separated row per run: step time, GPU-hours, GPU time split, slot fill, tokens per
second, mean reward of the last 20 steps, last evaluation. `--target` adds the seconds until the
20-step mean training reward first reached that value.

```bash
turbo-rl eval runs/run_a
```

This evaluates `final/` again and appends rows marked `rerun: true` to `eval.jsonl`. It needs a
run with `run.save_final: true`.
