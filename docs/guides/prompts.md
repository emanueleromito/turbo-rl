# Choosing the problems

A group where every answer got the same score teaches nothing. The trainer skips it, but the engine
has already spent time writing it. Two settings help: replace those groups, and pick better
problems in the first place.

## Replace groups that teach nothing

```yaml
rollout:
  refill: true
```

With **refill**, a group whose answers all scored the same is dropped and a new prompt starts in its
place. Every step then trains on a full batch of useful groups. It costs extra generation, so there
is a limit per step (`rollout.refill_max_groups`, by default twice `prompts_per_step`). Past it,
such groups count as usual.

## Pick problems at the right level

```yaml
tasks:
  difficulty: 1
  selector: curriculum
  curriculum: {promote: true}
```

The **curriculum** follows how often the model solves each kind of problem. Kinds it almost always
solves, or never solves, are paused for a while and then tried again. With `promote`, a task the
model has learned moves up one difficulty level.

What a level means is up to your class: `build` receives it as `difficulty`. In the arithmetic
example each level adds one digit. Promotion works only from level 1, because 0 means "no levels".

A lighter choice is `selector: adaptive`. It pauses nothing, and picks a kind of problem less often
the more its groups all score the same.

Add both blocks to `my_run.yaml`. In `steps.jsonl`, `dropped_zero_groups` counts the groups that
were replaced.

## In detail

- **Refill** (DAPO dynamic sampling) works in both modes. With the long queue, the new prompts are
  new problems, not queued ones. Dropped groups still update the selector and count in
  `reward_mean` and `zero_variance_share`. `refill_groups` is logged too.
- **Buckets.** Both selectors work on buckets of (task, difficulty, language). They see every scored
  group, also the dropped ones, and their state is saved in checkpoints.
- **Adaptive.** Keeps a moving average (smoothing 0.1) of how often a bucket's groups have identical
  rewards, and keeps each problem with probability one minus that share, at least 0.1.
- **Curriculum.** Uses the pass rates of a bucket's last `window` groups. With at least `min_groups`
  of them, a bucket whose mean is at least `easy` or at most `hard` is closed, then opened again
  after `readmit_after` steps with an empty window. At least one bucket stays open. A task whose
  pass rate over all its languages reaches `promote_at` moves one level up, if the source can build
  it. With `adaptive_weights`, open buckets also get the adaptive weight.
- **Evaluation** stays at `tasks.difficulty`, so its numbers can be compared over the whole run.
- **Training order.** Pass `e` over the data uses seeds `problem_seed + e * items_per_task + i`, so a
  second pass sees new problems. The order is shuffled per pass. Languages take turns, and the
  order of (task, seed) does not depend on the language list.
- **Runs you want to compare** should see the same problems. `tasks.matched: true` turns the
  selectors off, so the problems depend only on the problem seed, the task list and
  `items_per_task`. Batches can still differ a little, because over-request depends on timing.

Next: [see where the GPU time goes](gpu-time.md).
