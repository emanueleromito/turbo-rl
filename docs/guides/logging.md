# Follow a run

A run of hours needs a way to look in. The simplest one needs no setup: a line is added to
`steps.jsonl` after every step, and to `eval.jsonl` after every evaluation.

```bash
tail -f runs/my_run/steps.jsonl
```

To read the answers themselves, for example to find out why a score is 0, set
`logging.sample_groups` (training) or `logging.sample_eval_problems` (evaluation). The answers and
their rewards go to [`samples.jsonl`](../reference/files.md#samplesjsonl). With
`logging.sample_tokens: true`, each line also has the tokens of the answer and their log-probs, to
see where the model was unsure, where a repetition starts or where an answer was cut.

For curves without a tracker, write them to one HTML file and open it in a browser:

```bash
turbo-rl report runs/strict runs/my_run --html report.html
```

It holds the [summary table](../reference/cli.md#turbo-rl-report) and one chart per metric, with one
line per run. It uses no JavaScript and loads nothing from elsewhere, so you can copy it to another
machine. A run that is still going can be included. The page does not update by itself: run the
command again, or use the [dashboard](#watch-runs-in-a-browser).

A run with `samples.jsonl` also gets a "Sampled answers" section: its newest 20 answers, newest step
first (`--samples N` changes the number, 0 leaves the section out). Click an answer to open it. With
`logging.sample_tokens: true`, the background of a token is stronger the less probable the token
was, and pointing at it shows the probability. The page then holds the answer texts: check them
before you share it.

## Watch runs in a browser

```bash
turbo-rl dashboard runs
```

Open the printed address to see each run's last step and reward, and whether it finished; each run
has a page of curves and one of sampled answers. All but the answers page reload every 10 seconds.
The dashboard only reads files: to pause or change a run, use [`turbo-rl ctl`](control.md).

From another machine, start it with a fixed port and forward that port over SSH:

```bash
turbo-rl dashboard runs --port 8765          # on the training machine
ssh -L 8765:127.0.0.1:8765 user@host         # on yours, then open the printed address
```

A browser sends a cookie for 127.0.0.1 to every server on that host, on any port, so do not use the
same browser for local servers that you do not trust.

## Trackers

For curves in a tracker, send the same numbers to TensorBoard, Weights & Biases, MLflow or SwanLab. The first
three are extras to install, for example `uv pip install -e ".[tensorboard]"`. SwanLab has no
extra: `pip install swanlab`. Set this in `my_run.yaml`:

```yaml
logging:
  tensorboard: true
```

```bash
tensorboard --logdir runs/my_run/tensorboard
```

The others work the same way:

```yaml
logging:
  wandb: true                 # needs .[wandb]
  wandb_project: turbo-rl
  mlflow: true                # needs .[mlflow]
  swanlab: true               # needs the swanlab package
  swanlab_mode: online        # or offline, local
```

SwanLab writes its own files under `swanlab/` in the run directory. It has the summary numbers as
`summary/<name>`, logged at the last step.

A resumed run continues the same W&B, MLflow and SwanLab runs. Their ids are kept in `wandb_id.txt`,
`mlflow_id.txt` and `swanlab_id.txt` in the run directory. A new run (without `--resume`, or with
`--resume auto` and no checkpoint file) gets new ones, also when its directory was used before.

## What to look at

What to look at first:

- `reward_mean` should rise. If it stays flat, look at `zero_variance_share`: near 1 means the
  problems are [too easy or too hard](prompts.md).
- `truncated_share` is the share of answers cut off at the token limit. If it grows, raise
  `rollout.max_new_tokens`.
- `agreement_gap` should stay small.
- `entropy_mean` estimates how varied the sampled tokens are. A steady fall towards 0 means the
  model's answers are getting close to deterministic.

To also get MFU, the share of the GPU's peak speed you are using, set `logging.gpu_peak_tflops` to
the figure on your GPU's datasheet for the dtype you train in.

## Be told when a run stops

A run that hangs, or whose machine dies, sends nothing. Uptime and cron monitoring services give you
an address and alert when it has not been requested for a while. Set that address before the run:

```bash
export TURBO_RL_HEARTBEAT_URL=https://monitor.example.com/ping/your-id
```

turbo-rl then sends a GET to it after the agreement check at the start, after each step and each
evaluation, and while the run is paused through the [control API](control.md). The pings follow the
run's progress, so a hung step stops them. They are at least 30 seconds apart.

- Set the service's limit above your longest step plus evaluation, plus those 30 seconds and the
  time to save a checkpoint.
- Nothing is sent during start-up, also during the start-up after a worker restart.
- The pings also stop when a run finishes or is stopped, so the service alerts then too unless you
  pause its check.
- The request has no body and adds nothing to the address. Its User-Agent is `turbo-rl`.
- The address is a secret, so it is not a config key and is not written to the run directory. It
  must start with `http://` or `https://`; a user name and password in it are not supported.
- A failed request does not stop the run. The first failure gives a warning without the address. A
  request times out after 10 seconds without a reply.

Next: [checkpoints and restarts](resume.md).
