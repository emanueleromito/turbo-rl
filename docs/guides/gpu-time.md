# Where the GPU time goes

Before making a run faster, find out what it is waiting for. A profiler is always on, so your
runs already have the answer:

```bash
turbo-rl report runs/my_run
```

| Column | High means |
|---|---|
| `generate` | The engine is writing answers. Often the largest part |
| `train` | Forward and backward passes |
| `sync` | Copying new weights into the engine |
| `idle` | Nothing is running |

The four add up to 100. Then look at `slot_fill_mean`. The engine writes many answers side by side,
each in a **slot**, and this is the share of slots in use while generating. A run can show a lot of
`generate` and still have most slots empty, because a few long answers are holding up the step.

| What you see | What to try |
|---|---|
| Low slot fill, a few very long answers | [Carry-over mode](carry-over.md), or a lower `rollout.max_new_tokens` |
| Low slot fill, all answers short | A higher `rollout.prompts_per_step` |
| High `train` | [LoRA](lora.md) |
| Out of memory while training | A lower `rollout.engine_memory_fraction` or `train.micro_batch`, or set `train.micro_batch_tokens` |

`rollout.straggler_stop: true` is a stronger cure for long answers: it cuts the last ones of a group
short. This leans the model towards short answers, so it is off by default. In detail: when at least
75% of a group has finished and the rest are all past 128 tokens, those are stopped, up to 5% of the
engine's slots per step (TailRoll). They are counted as `stopped_answers` in `steps.jsonl`.

Every figure is defined under [Metrics](../reference/metrics.md).

## Compare runs

```bash
turbo-rl report runs/strict runs/my_run --target 0.6
```

`--target` adds the seconds until the mean training reward over 20 steps first reached that value.
It is a better question than "how fast is a step", because a faster step that teaches less is no
gain.

## Profile another trainer

The profiler can also watch any other training command on the same GPUs:

```bash
turbo-rl profile --name other_run -- python train.py --your-arguments
```

It samples every visible GPU while the command runs and writes `gpu.jsonl` and `summary.json` to
`runs/other_run/`.

Next: [stop waiting for slow answers](carry-over.md).
