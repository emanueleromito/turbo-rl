# Checkpoints and restarts

Machines crash, and cheap cloud ones can be taken back at any time. A run saves its state every 50
steps, and you can go on from there:

```bash
turbo-rl train my_run.yaml --resume runs/my_run
```

The logs are cut back to the checkpoint's step, so they read as if the run never stopped.

For a long run, save more often, keep a spare file, and let turbo-rl restart by itself when a GPU
worker dies. Set this in `my_run.yaml`:

```yaml
cluster:
  checkpoint_every_steps: 25
  keep_checkpoints: 2         # if the newest file is damaged, the one before is used
  max_restarts: 2             # restart lost workers and resume, up to 2 times
```

If the whole machine can disappear, put `run.output_dir` on a disk that survives it. If saving takes
long, `cluster.async_checkpoint: true` writes the file in the background.

## In detail

- **What is saved.** Weights, optimizer and learning rate schedule, the position in the training
  problems, the selector, the long queue and open prompts, random state, the step and the counters.
- **Exactness.** A strict run resumes exactly. A carry-over run does not: answers that were waiting
  are not in the checkpoint, and their prompts are generated again.
- **Crash while saving.** The file is written under a temporary name, then renamed, so a crash leaves
  the previous one whole.
- **Restarts.** All workers are started again, not only the lost one. Each restart is listed in
  `summary.json` under `restarts`. If there is no checkpoint yet, the run begins again from step 0
  with new logs.
- **The final model** goes to `final/` when `run.save_final` is true, unless the run was ended with
  `turbo-rl ctl ... stop`.

Next: [change a run while it trains](control.md).
