# Inside a step

Your first run repeated the same step 200 times. This page explains that step, because most of
turbo-rl's settings change one part of it.

## The problem: slow answers

`configs/strict.yaml` trains on 8 prompts per step with 8 answers each. The plain way is to write
all 64 answers, then train on them. But answers have different lengths. Most finish early, a few go
on and on, and the GPU waits for those few with almost nothing to do.

turbo-rl does three things about it.

**It starts more prompts than it needs.** The step wants 8 groups and starts 10. When 8 are done,
the step closes without waiting for the last 2.

**It keeps the slow prompts for later.** Dropping them would teach the model only from prompts with
short answers. They go to a **long queue** instead. When the queue holds a full step's worth, they
run together, and slow prompts no longer hold up fast ones.

**It starts training early.** Once half the groups are scored and the engine has free room, the
trainer begins on the finished groups while the last answers are still being written. This is
called **tail fill**. The weights still change once, at the end, so the update is the same as
without it.

After the update, the new weights go into the engine and the next step begins. Every answer in a
step comes from the current weights, which is why this mode is called **strict**. It is the default.
Later you will meet [carry-over](carry-over.md), which relaxes that rule to gain speed.

## See the difference

`configs/sync.yaml` is the same run with all three turned off:

```bash
turbo-rl train configs/sync.yaml
turbo-rl report runs/sync runs/strict
```

Compare `step_time_mean_s` and `idle`. How big the difference is depends on your tasks: if all
answers have about the same length, there is little waiting to remove.

| Setting | Default in strict mode | Off |
|---|---|---|
| `rollout.over_request` | `1.25` | `1.0` |
| `rollout.long_queue` | `true` | `false` |
| `train.tail_fill` | `true` | `false` |

There is nothing to add to `my_run.yaml`: all three are already on.

## In detail

One strict step (`StrictScheduler.run_step`):

1. **Pick prompts.** The step needs `need = rollout.prompts_per_step` groups and launches
   `n = ceil(need * rollout.over_request)`. If the long queue holds at least `need` prompts, the
   step takes exactly `need` of them and no new ones. Otherwise it takes `n` new prompts. With
   `rollout.long_queue: false`, queued prompts go first, then new ones, `n` in total.
2. **Generate.** Each prompt becomes a group of `rollout.group_size` answers. Finished answers
   are scored on the CPU while the others are still being written.
3. **Tail fill.** It starts when at least `need / 2` groups are scored and fewer than half the
   engine slots are busy. Gradients add up; the optimizer steps once, after the last group.
4. **Close.** At `need` groups the others are cancelled and their prompts are queued (RollPacker's
   tail batching).
5. **Update.** Without tail fill, one `trainer.step` on all groups. With it, the last gradients and
   the optimizer step.
6. **Sync.** The new weights go into the engines on the same GPU: copied in
   place with full fine-tuning, loaded as a new adapter with LoRA.

`rollout.prompts_per_step` counts prompts over all GPUs. The same config trains on the same amount
of data on any number of them.

Next: [your own tasks](tasks.md).
