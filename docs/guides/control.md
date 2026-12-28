# Control a running run

```bash
export TURBO_RL_TOKEN=$(python -c "import secrets; print(secrets.token_hex(16))")
```

```yaml
control: {enabled: true}
```

Then, from another shell with the same token:

```bash
turbo-rl ctl runs/my_run status
turbo-rl ctl runs/my_run pause
turbo-rl ctl runs/my_run resume
turbo-rl ctl runs/my_run set train.learning_rate=5e-6 eval.every_steps=25
turbo-rl ctl runs/my_run checkpoint
turbo-rl ctl runs/my_run stop
```

Commands act between steps. `stop` writes a checkpoint and ends the run without `final/`;
`--resume` goes on from there. A changed learning rate is kept in the checkpoint. The other keys
are not, so put them in the config when you resume.
