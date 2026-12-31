# API reference

Everything you can call, set or read. To learn turbo-rl, start with the [guides](../guides/index.md).

| Page | What it holds |
|---|---|
| [Command line](cli.md) | The `turbo-rl` commands, their options, and environment variables |
| [Config](config.md) | Every key of the YAML file, with type and default |
| [Run files](files.md) | Every file a run writes, field by field |
| [HTTP control](http.md) | The requests a running training accepts |
| [Metrics](metrics.md) | What each figure means and how it is measured |

**Python**

| Page | Modules |
|---|---|
| [Runs](python/run.md) | `config`, `controller`, `eval`, `control` |
| [Tasks](python/tasks.md) | `tasks.base`, `tasks.python_source`, `tasks.jsonl`, `tasks.verifiers_env` |
| [Rewards](python/rewards.md) | `rewards.guards`, `rewards.pool` |
| [Engines](python/engine.md) | `engine.base`, `engine.vllm`, `engine.hf`, `engine.prompting`, `engine.vllm_compat` |
| [Trainer and loss](python/trainer.md) | `trainer.ddp`, `trainer.loss` |
| [Scheduling](python/scheduling.md) | `scheduler`, `selector`, `buffer` |
| [Cluster](python/cluster.md) | `cluster.launcher`, `cluster.ray_launcher`, `cluster.kubernetes`, `cluster.worker`, `cluster.transport`, `cluster.checkpoint`, `cluster.remote` |
| [Profiling and logging](python/profiling.md) | `profiler.events`, `profiler.nvml`, `profiler.summary`, `report`, `dashboard`, `loggers`, `wandb_log`, `heartbeat` |

Most people only need two things from Python: [`Problem`](python/tasks.md#turbo_rl.tasks.base.Problem),
to write their own tasks, and [`train`](python/run.md#turbo_rl.controller.train), to start a run from
a script:

```python
from turbo_rl.config import load_config
from turbo_rl.controller import train

if __name__ == "__main__":  # needed: scoring starts new processes
    cfg = load_config("my_run.yaml")
    cfg.run.steps = 50
    run_dir = train(cfg)
```

The rest is internal and can change between versions.
