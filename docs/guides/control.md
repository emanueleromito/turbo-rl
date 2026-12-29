# Change a run while it trains

Sometimes the learning rate is too high at step 300, or you need the GPUs for an hour. You can talk
to a running training instead of killing it.

Turn it on in `my_run.yaml`:

```yaml
control: {enabled: true}
```

The run refuses to start without a secret token, so that nobody else on the machine can control it:

```bash
export TURBO_RL_TOKEN=$(python -c "import secrets; print(secrets.token_hex(16))")
turbo-rl train my_run.yaml
```

Then, from another shell with the same token:

```bash
turbo-rl ctl runs/my_run status
turbo-rl ctl runs/my_run pause
turbo-rl ctl runs/my_run resume
turbo-rl ctl runs/my_run set train.learning_rate=1e-6 eval.every_steps=25
turbo-rl ctl runs/my_run checkpoint
turbo-rl ctl runs/my_run stop
```

`stop` saves a checkpoint and ends the run without writing `final/`; `--resume` goes on from there.

## In detail

- Commands act between steps, never inside one, and are logged to `control.jsonl`.
- `set` takes only [four keys](../reference/config.md#keys-the-control-api-can-change). A changed
  learning rate is kept in the checkpoint. The others are not, so put them in the config when you
  resume.
- It is a small HTTP server on `control.host` (127.0.0.1) and `control.port` (0: any free port). The
  address is written to `control.json` in the run directory, and every request needs the token.

Next: [several machines](multi-machine.md).
