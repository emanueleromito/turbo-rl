# Profile another trainer

turbo-rl's profiler can also watch any other training command, so you can compare it with a
turbo-rl run on the same GPUs:

```bash
turbo-rl profile --name other_run -- python train.py --your-arguments
```

It samples every visible GPU while the command runs and writes `gpu.jsonl` and `summary.json` to
`runs/other_run/`. What the figures mean is under [Metrics](../reference/metrics.md).
