# Control, logging and launchers

**Control API.** With `control.enabled: true` the controller serves a small HTTP API
(`control.py`) on `control.host` (127.0.0.1) and `control.port` (0: any free port). The address is
written to `<run_dir>/control.json`. Every request needs `TURBO_RL_TOKEN` as a bearer token; the
run refuses to start without it. `turbo-rl ctl <run_dir> <command>` sends one of `status`,
`pause`, `resume`, `checkpoint`, `stop` (checkpoint, then end the run) or `set key=value ...`.
`set` takes only the four keys in the [config reference](../reference/config.md#keys-the-control-api-can-change).
Commands act between steps, never inside one, and each is logged to `control.jsonl`.

**Logging.** `steps.jsonl` and `eval.jsonl` are appended as each step and evaluation ends, so
`tail -f` follows a run. `loggers.py` mirrors them to Weights & Biases (`logging.wandb`),
TensorBoard (`logging.tensorboard`, under `<run_dir>/tensorboard`) and MLflow (`logging.mlflow`).
Each is an optional extra and fails at start if not installed. A resumed run continues the same
W&B run (id in `wandb_id.txt`) and MLflow run (id in `mlflow_id.txt`).

**Launchers** (`cluster.launcher`, `cluster/launcher.py`):

- `local` (default): workers on this machine, one per visible GPU.
- `ssh`: `cluster.hosts_file` lists one host per line (blank and `#` lines skipped). GPUs are
  counted with `nvidia-smi` over SSH. Workers start with `cd <same directory>` on each host, so the
  package and model must be at the same path. The controller binds `*:controller_port` and gives
  the workers an address of this machine that the hosts can reach. This machine's GPUs are used
  only if it is in the hosts file.
- `slurm`: run `turbo-rl train` inside an allocation. It reads the nodes with
  `scontrol show hostnames $SLURM_JOB_NODELIST` and starts one task per GPU with `srun`.
- `external`: starts nothing and waits for `cluster.workers` workers started by another tool
  (`turbo-rl worker --controller <host>:<port> --gpu <i>`).

**Token.** `local`, `ssh` and `slurm` make a random token per run and pass it to the workers (on
stdin for ssh, in the environment for slurm). `external` needs the same `TURBO_RL_TOKEN` on the
controller and every worker.

The DDP master is the first worker: on the controller's host, or at the first remote host's
address. With full fine-tuning, the gradient exchange is limited by the network; LoRA sends far
less.
