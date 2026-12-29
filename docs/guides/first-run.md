# First run

## Launch it

```bash
turbo-rl train configs/strict.yaml
```

This trains Qwen3-0.6B on small arithmetic problems (`examples/arithmetic.py`). The first time, it
downloads the model from the Hugging Face Hub. It uses every GPU it can see, on a workstation or
a cloud machine. To use only some of them:

```bash
CUDA_VISIBLE_DEVICES=0,1 turbo-rl train configs/strict.yaml
```

No GPU at hand? See [Without a GPU](#without-a-gpu).

## Look at the result

```bash
turbo-rl report runs/strict
```

This prints one row per run, with columns separated by tabs. Three are worth a look now:

- `reward_mean_last20`: the mean reward of the last 20 steps. The highest score here is 1.1: 1 for
  a right answer and 0.1 for the right format.
- `generate`, `train`, `sync`, `idle`: how the GPU time was split, in percent.
- `eval:...`: accuracy on problems the run never trained on.

Everything else is in `runs/strict/`:

| File | What it holds |
|---|---|
| `config.yaml` | The full config, defaults filled in |
| `steps.jsonl` | One record per step: reward, step time, GPU time split, counters |
| `eval.jsonl` | Accuracy per task and language at each evaluation |
| `gpu.jsonl` | GPU samples from NVML (none on the CPU) |
| `events.jsonl` | When each GPU started and stopped generating, training and syncing (several GPUs only) |
| `summary.json` | Run totals, seeds, versions, agreement check, restarts |
| `checkpoints/` | Training state, to resume from |
| `control.jsonl` | Commands sent with `turbo-rl ctl` |
| `final/` | The trained model and tokenizer, if `run.save_final` is true |

Every field is listed under [Run files](../reference/files.md).

## Make it yours

Copy the config. The rest of the guides build on this copy:

```bash
cp configs/strict.yaml my_run.yaml
```

```yaml
run:
  name: my_run                  # results go to runs/my_run/
```

The settings you are most likely to change first:

- `model.name`: any causal language model that vLLM and transformers both support, and that fits on
  one GPU next to its trainer. Change or remove `model.revision` with it: that is the commit of the
  example model.
- `run.steps`, `rollout.prompts_per_step`, `rollout.group_size`: how long and how wide to train.
- `rollout.engine_memory_fraction`: the share of GPU memory vLLM takes. Lower it if training runs
  out of memory.

!!! note "One section per name"
    When a guide says to set `rollout.refill`, put `refill` inside the `rollout:` section you
    already have. If the file has two `rollout:` sections, YAML keeps only the last one and says
    nothing.

## Without a GPU

This checks that everything works, on any system. It is slow and the model will not learn much.
Save it as `configs/cpu.yaml`:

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

Next: [what happens inside a step](step.md).
