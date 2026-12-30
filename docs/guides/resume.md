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
  restart_wait_seconds: 1800  # keep trying for 30 minutes if a machine is still away
```

If the whole machine can disappear, put `run.output_dir` on a disk that survives it. If saving takes
long, `cluster.async_checkpoint: true` writes the file in the background.

## A copy on S3 or GCS

turbo-rl can also copy each checkpoint to a bucket. Install the package for your storage,
`pip install s3fs` for `s3://` or `pip install gcsfs` for `gs://`, and add:

```yaml
cluster:
  checkpoint_url: s3://my-bucket/runs  # or gs://my-bucket/runs
  async_checkpoint: true               # upload in the background
```

- **What is copied.** After each checkpoint is written, to `<checkpoint_url>/<run.name>/`: the
  files a resume needs (`config.yaml`, `steps.jsonl`, `eval.jsonl`, `samples.jsonl`,
  `control.jsonl`, `logged_steps.json`, `wandb_id.txt`, `mlflow_id.txt`, `swanlab_id.txt`, those
  that exist), then the checkpoint. `keep_checkpoints` applies there too. `gpu.jsonl`, `events.jsonl` and `final/` are not
  copied, and the local files stay as they are.
- **Time.** Without `async_checkpoint` each step that saves waits for the upload. With it, the
  upload runs in the background, and the next checkpoint waits for it to end.
- **Errors.** A failed upload prints a warning and the run goes on; the next checkpoint tries again.
- **A used address.** A new run is refused if its folder already has checkpoints; delete them
  yourself or change `run.name`. This check lists the folder, it does not test writing.
- **Access.** `s3fs` and `gcsfs` find the credentials the way they usually do; keep them out of the
  config. Anyone who can read the bucket can read the run.
- **Resume.** With `checkpoint_url` in the config, `--resume` also looks in the bucket, see below.

### On a new machine

Install turbo-rl and the storage package, set up the credentials, and use the same config file. The
last part of the `--resume` path must be the run's `run.name`; the directory does not have to exist:

```bash
turbo-rl train my_run.yaml --resume runs/my_run
```

- **What is downloaded.** If `<checkpoint_url>/my_run/` has a checkpoint with a higher step than the
  newest one in the run directory, or the directory has none, all such checkpoints and the record
  files are downloaded; the record files replace the local ones. Otherwise nothing is downloaded.
  The steps are compared by file name, before any file is read.
- **Errors.** If the bucket cannot be read, the resume stops with the error, even when the run
  directory has a checkpoint. To use the local files only, remove `checkpoint_url` from the config.
- **What is missing.** `gpu.jsonl` and `events.jsonl` from before the checkpoint are not in the
  bucket, so the NVML figures in `summary.json` cover only the time after it.
- **Restarts** after a lost worker, inside a running process, use the local files.

## Machines that can be taken away

A cloud spot machine or a Kubernetes pod can be replaced, and the new one runs the same command as
the old one. Give it this command:

```bash
turbo-rl train my_run.yaml --resume auto
```

It uses the run directory `<run.output_dir>/<run.name>`. If there is a checkpoint file for the run,
there or under `cluster.checkpoint_url`, the run resumes; if not, a new run starts. The checkpoints
must outlive the machine, so set `checkpoint_url` or put `run.output_dir` on a disk that survives it.

- A run lost before its first checkpoint starts again from the beginning.
- If there are checkpoint files but none can be read, the command fails and leaves them in place.
- A changed config with the same `run.name` resumes the earlier run. For a new run, change
  `run.name`.
- From Python: `train(cfg, resume="auto")`.

## In detail

- **What is saved.** Weights, optimizer and learning rate schedule, the position in the training
  problems, the selector, the long queue and open prompts, random state, the step and the counters.
  In carry-over mode also the scored answers waiting to be trained on. A checkpoint is read as
  data and cannot run code.
- **Exactness.** A strict run resumes exactly. A carry-over run does not:
    - Answers still being written or scored at the save are lost. Their prompts are generated again
      from the first token, with a new seed and the weights of the checkpoint.
    - Which groups finish first depends on timing, so a carry-over run is not repeatable even
      without a stop.
    - On several GPUs a saved answer may be trained on another GPU than the one that wrote it.
- **Changed settings.** Saved answers are not used, and their prompts are generated again, if they
  are now older than `train.max_version_lag` allows, if `rollout.group_size` changed, or if the run
  is resumed in strict mode.
- **Crash while saving.** The file is written under a temporary name, then renamed, so a crash leaves
  the previous one whole.
- **Restarts.** All workers are started again, not only the lost one. Each restart is listed in
  `summary.json` under `restarts`. If there is no checkpoint yet, the run begins again from step 0
  with new logs.
- **Waiting for a machine.** By default the workers are started once after a loss, and a failed
  start ends the run. With `cluster.restart_wait_seconds` a failed start is tried again, 10 seconds
  later, until that time is over; then the run ends with the last error. Each failed try prints a
  warning. The time is checked between tries, and one try can wait up to 600 seconds for the
  workers, so the run can end later than the value says. All tries count as one restart. Until the
  workers have come up once, a failed start is not waited for, so a wrong config fails without this
  delay (a worker process that exits during startup still counts as lost, for `max_restarts`).
  Control commands sent during the wait apply only after the run goes on.
- **W&B, MLflow, SwanLab and TensorBoard** get each step and each eval step once: what
  was sent first is kept, and the repeated steps are not sent again. In carry-over mode the repeated
  steps can differ from the first ones, so `steps.jsonl` and `eval.jsonl` are the record.
- **The final model** goes to `final/` when `run.save_final` is true, unless the run was ended with
  `turbo-rl ctl ... stop`.

Next: [change a run while it trains](control.md).
