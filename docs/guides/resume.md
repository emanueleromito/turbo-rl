# Resume and restarts

```bash
turbo-rl train configs/my_run.yaml --resume runs/my_run
```

The run goes on from its newest good checkpoint. The logs are cut back to that step, so they read
as if the run never stopped. A strict run trains on the same problems as one that never stopped;
a carry-over run regenerates the answers that were waiting in its buffer.

```yaml
cluster:
  checkpoint_every_steps: 25
  keep_checkpoints: 2         # a damaged newest file is skipped
  max_restarts: 2             # restart lost workers and resume, up to 2 times
```
