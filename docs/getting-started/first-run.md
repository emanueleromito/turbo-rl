# First run on the CPU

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

```bash
turbo-rl train configs/cpu_first.yaml
```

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

Before the first update the run compares engine and trainer log-probs (see [Engine/trainer agreement](../guides/agreement.md)).

## Read the results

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
