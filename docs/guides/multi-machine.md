# Several machines

On one machine there is nothing to set: with more than one visible GPU, the run starts one worker
per GPU. `rollout.prompts_per_step` is the global batch.

**SSH.**

```yaml
cluster:
  launcher: ssh
  hosts_file: hosts.txt       # one host per line; blank lines and # comments are skipped
  controller_port: 5555
```

Each host needs passwordless SSH, the repository at the same path with the same Python, and a
route back to this machine on `controller_port`. Workers start in the same directory as the
controller. This machine trains only if it is in the hosts file.

**Slurm.** Set `cluster.launcher: slurm` and run `turbo-rl train` inside the allocation, from a
batch script. It reads the node list and starts one worker per GPU with `srun`.

**External** (Kubernetes, a cloud service, anything that starts the machines itself):

```yaml
cluster:
  launcher: external
  workers: 16                 # total GPUs
```

Put the same secret in `TURBO_RL_TOKEN` on every machine. Run `turbo-rl train` on one machine and,
on every machine, once per GPU:

```bash
turbo-rl worker --controller <host>:<port> --gpu <i>
```

Runs over several machines have only been tested on one machine so far (see
[Known limits](../limits.md)).
