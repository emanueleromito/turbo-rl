# Follow a run

A run of hours needs a way to look in. The simplest one needs no setup: a line is added to
`steps.jsonl` after every step, and to `eval.jsonl` after every evaluation.

```bash
tail -f runs/my_run/steps.jsonl
```

To read the answers themselves, for example to find out why a score is 0, set
`logging.sample_groups` (training) or `logging.sample_eval_problems` (evaluation). The answers and
their rewards go to [`samples.jsonl`](../reference/files.md#samplesjsonl).

For curves, send the same numbers to TensorBoard, Weights & Biases or MLflow. Each is an extra to
install, for example `uv pip install -e ".[tensorboard]"`. Set this in `my_run.yaml`:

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
```

A resumed run continues the same W&B and MLflow runs. Their ids are kept in `wandb_id.txt` and
`mlflow_id.txt` in the run directory. A new run (without `--resume`, or with `--resume auto` and no
checkpoint file) gets new W&B and MLflow runs, also when its directory was used before.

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

Next: [checkpoints and restarts](resume.md).
