# Sampling

What is generated, and in which order.

- **Over-request and long queue.** See [A training step](step.md). `rollout.over_request: 1.0`,
  `rollout.long_queue: false` and `train.tail_fill: false` give the plain synchronous loop
  (`configs/pilot_sync.yaml`).
- **Straggler stop** (`rollout.straggler_stop`, off by default). When at least 75% of a group has
  finished and the answers left are all past 128 tokens, those answers are stopped, up to 5% of the
  engine's slots per step (TailRoll). A stopped answer's loss is masked after its last token. The
  count is `stopped_answers` in `steps.jsonl`.
- **Refill** (`rollout.refill`, DAPO dynamic sampling). A scored group with zero advantage is
  dropped and a new prompt is opened in its place, so the step trains on `prompts_per_step` groups
  with signal. At most `rollout.refill_max_groups` groups are dropped per step (default
  `2 * prompts_per_step`); after that, zero groups are kept as usual. With the long queue, refill
  prompts are new problems, not queued ones. Works in both modes. Dropped groups still update the
  selector and count in `reward_mean` and `zero_variance_share`; `dropped_zero_groups` and
  `refill_groups` are logged.
- **Training order** (`tasks/base.py` `TrainSampler`). Pass `e` over the data uses seeds
  `problem_seed + e * items_per_task + i`, so a second pass sees new problems. The (task, i) keys
  are shuffled per pass. The language of each problem is round-robin over the task's languages.
  The (task, seed) order does not depend on the language list.
- **Adaptive selector** (`tasks.selector: adaptive`). A bucket is (task, difficulty, language). The
  selector keeps a moving average (smoothing 0.1) of how often a bucket's groups have identical
  rewards, and keeps each problem with probability one minus that share, at least 0.1.
- **Curriculum** (`tasks.selector: curriculum`, settings in `tasks.curriculum`). Keeps the pass
  rates of a bucket's last `window` groups. With at least `min_groups` of them, a bucket whose mean
  is at least `easy` or at most `hard` is closed, then opened again after `readmit_after` steps
  with an empty window. At least one bucket stays open. With `promote: true`, a task whose pass
  rate over all its languages reaches `promote_at` moves one difficulty up, to the highest level
  the source can build; only tasks with `tasks.difficulty >= 1` are promoted. With
  `adaptive_weights`, open buckets also get the adaptive weight. Evaluation stays at
  `tasks.difficulty`.
- **Matched runs** (`tasks.matched: true`). Forces the selector off, so the problems depend only on
  the problem seed, the task list and `items_per_task`. Runs that differ only in language then see
  the same problems in the same order. Batches can still differ a little, because over-request
  depends on timing; `steps.jsonl` keeps the prompts of every step.

The selector and the curriculum see every scored group, also the dropped ones, and their state is
saved in checkpoints.
