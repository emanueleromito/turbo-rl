# Several GPUs and machines

On one machine there is nothing to set. The run starts one worker per visible GPU, and
`rollout.prompts_per_step` is split over them.

For more than one machine, choose how the workers are started. If you have only one, skip to
[the full run](full-run.md).

!!! note
    Runs over several machines have only been tested on one machine so far (see
    [Known limits](../limits.md)).

## SSH

```yaml
cluster:
  launcher: ssh
  hosts_file: hosts.txt       # one host per line; blank lines and # comments are skipped
  controller_port: 5555
```

Each host needs passwordless SSH, the repository at the same path with the same Python, and a
route back to this machine on `controller_port`. The model must be at the same path too if it is a
local one. This machine trains only if it is in the hosts file.

## Slurm

Set `cluster.launcher: slurm` and run `turbo-rl train` inside the allocation, from a batch script.
It reads the node list and starts one worker per GPU with `srun`.

## Ray

```yaml
cluster:
  launcher: ray
  workers: 16                 # total GPUs
  controller_port: 5555
  controller_address: null    # set it if workers cannot reach the address Ray reports
```

The Ray cluster must already be running, with this machine part of it. Run `turbo-rl train` on this
machine. It starts one task per worker, each asking Ray for one GPU. If there are not enough free
GPUs, the tasks wait, and the run ends with an error after 600 s.

- Install Ray yourself (`pip install ray`): turbo-rl does not depend on it.
- Every node needs turbo-rl installed with the same Python version, the same working directory, and
  a route to this machine on `controller_port`.
- A local model, and the task files and code the config uses (such as a local `tasks.path` file),
  must be at the same path on every node, because each worker reads them.
- The run directory must be on a shared disk, because a worker writes `final/`.
- Anyone who can use the Ray cluster can run code on it, so use one that only trusted people can
  reach.

## SkyPilot

[SkyPilot](https://docs.skypilot.ai) starts cloud machines and runs the same commands on each of
them. Install it yourself: turbo-rl does not depend on it, and does not rent machines itself.

```yaml
cluster:
  launcher: skypilot
```

The controller starts no workers. It waits for `SKYPILOT_NUM_NODES` times
`SKYPILOT_NUM_GPUS_PER_NODE` of them, which SkyPilot sets inside a task. A set `cluster.workers`
wins over these.

[`examples/skypilot.yaml`](https://github.com/emanueleromito/turbo-rl/blob/main/examples/skypilot.yaml)
is a task for 2 machines. Put your config in `my_run.yaml` at the root of the checkout, choose the
GPUs under `resources`, set `TURBO_RL_TOKEN` to a long random string, and launch from the root:

```bash
sky launch -c NAME --secret TURBO_RL_TOKEN examples/skypilot.yaml
```

- **The machines cost money until `sky down NAME`**, also after the task has ended.
- The final model is in the run directory on the first worker's machine.
- Keep `cluster.max_restarts` at 0: inside a task nothing starts the workers again.
- For machines that can be taken back, use SkyPilot's managed jobs (`sky jobs launch`), which run
  the task again. Set [`cluster.checkpoint_url`](resume.md#a-copy-on-s3-or-gcs) and install `s3fs`
  or `gcsfs` in `setup`; `--resume auto` then goes on from the bucket.
- A managed job removes its machines when it ends, and `final/` is not copied to the bucket. To keep
  the final model, add a command to `run` that copies it after `turbo-rl train`.

## Kubernetes

Set `cluster.launcher: kubernetes`, `cluster.workers` (pods, one GPU each) and
`cluster.pod_template`, a file with a normal pod. Change its image, claim name and paths to yours:

```yaml
apiVersion: v1
kind: Pod
spec:
  containers:
    - name: worker
      image: registry.example.com/turbo-rl:latest   # the controller's turbo-rl version
      workingDir: /shared/project
      volumeMounts: [{name: shared, mountPath: /shared}]
  volumes: [{name: shared, persistentVolumeClaim: {claimName: shared}}]
```

`turbo-rl train` uses the installed `kubectl` and its current context to create a Secret with the
run token and a Job, and deletes both at the end. The first container becomes the worker: turbo-rl
sets its `command` and token, and a GPU limit and `workingDir` if unset. Other containers must end.

- Pods must reach the controller on `controller_port`: run it in a pod or on the same network, and
  set `cluster.controller_address` if its own address does not work.
- Your user needs `create`, `get` and `delete` on jobs and secrets.
- Put the config's files and the run directory on a shared volume, at the same path everywhere.
- A killed controller can leave objects behind. `kubectl delete job,secret -l app=turbo-rl` removes
  those of every run, so use it only when no other run is going. It looks in the current namespace:
  add `-n NAMESPACE` if the pod template sets `metadata.namespace`.

## Anything else

For a cloud service or any tool that starts the machines itself:

```yaml
cluster:
  launcher: external
  workers: 16                 # total GPUs
```

Put the same secret in `TURBO_RL_TOKEN` on every machine. Run `turbo-rl train` on one machine and,
on every machine, one command:

```bash
turbo-rl worker --controller <host>:<port> --gpu all --wait 600
```

It starts one worker per visible GPU. `--wait` is how long the workers wait for the controller to
answer (30 s by default), so they can be started before it listens. The host name must already
resolve when they start. To start the workers one by one, give `--gpu` a GPU index.

## In detail

- With full fine-tuning, the network between machines limits how fast gradients are exchanged. LoRA
  sends far less.
- `ssh` counts the GPUs with `nvidia-smi` on each host. `slurm` reads the nodes with
  `scontrol show hostnames $SLURM_JOB_NODELIST`.
- `local`, `ssh`, `slurm`, `ray` and `kubernetes` make a random token per run and pass it to the
  workers. Only `external` and `skypilot` need you to set it.
- The PyTorch master is the first worker: on the controller's host, or at the first remote host's
  address.
- One process, the controller, holds no model. It sends prompts to the workers and gets back tokens,
  log-probs and rewards, over TCP. Weights never cross the network: each engine copies them from the
  trainer on its own GPU.

Next: [everything together](full-run.md).
