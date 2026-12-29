# Everything together

If you followed the guides, `my_run.yaml` now holds all of this. The repository has
the same settings, with the example tasks, in `configs/full.yaml`, so you can also start here. It has
not been [run on a GPU](../limits.md#not-measured) yet, only on a CPU with a tiny model.

```yaml
run:
  name: full
  seed: 1
  steps: 200
  output_dir: runs
model:
  name: Qwen/Qwen3-0.6B-Base
  revision: da87bfb608c14b7cf20ba1ce41287e8de496c0cd
  dtype: fp16  # bf16 fails the agreement check on this model (gap 0.029, limit 0.02)
  max_model_len: 4096
  gradient_checkpointing: true
  lora:  # train an adapter, not the whole model
    enabled: true
    rank: 32
    alpha: 64
mode: carryover  # slow answers join a later step
rollout:
  backend: vllm
  group_size: 8
  prompts_per_step: 8
  max_new_tokens: 512
  temperature: 1.0
  engine_memory_fraction: 0.3
  refill: true  # replace groups that teach nothing
train:
  learning_rate: 2.0e-6
  warmup_steps: 10
  micro_batch: 8
  max_grad_norm: 1.0
  max_version_lag: 1  # answers at most one update old
loss:  # DAPO
  clip_high: 0.28
  overlong_buffer: 128
tasks:
  source: "examples/arithmetic.py:Arithmetic"  # your own tasks: copy that file, or use jsonl
  held_out_tasks: [subtract]  # only evaluated, never trained on
  items_per_task: 1000
  difficulty: 1
  selector: curriculum  # pause what is solved or hopeless, move up when a level is learned
  curriculum: {promote: true}
rewards:
  guards: [answer_tag, format_bonus, min_working, drop_truncated]
  format_bonus: 0.1
  min_working_chars: 50
eval:
  every_steps: 50
  seeds_per_task: 30
  max_new_tokens: 1024
  at_start: true
check:
  agreement_samples: 64
  agreement_max_gap: 0.02
logging:
  tensorboard: true  # needs the tensorboard extra
cluster:
  checkpoint_every_steps: 25
  keep_checkpoints: 2
  max_restarts: 2
control:
  enabled: true  # needs TURBO_RL_TOKEN
```

## Launch it

```bash
uv pip install -e ".[tensorboard]"
export TURBO_RL_TOKEN=$(python -c "import secrets; print(secrets.token_hex(16))")
turbo-rl train configs/full.yaml
```

For several machines, add a [launcher](multi-machine.md) to the `cluster:` section.

## What happens, in order

1. vLLM and the trainer are compared. If they [disagree](agreement.md), the run stops here.
2. The model is evaluated once, so you know where it starts.
3. The engine starts 12 groups and keeps that many going. The [curriculum](prompts.md) chooses the
   problems.
4. Each finished group is scored. If all its answers scored the same, another prompt replaces it.
5. At 8 useful groups the [adapter](lora.md) is updated, while the engine keeps writing. The new
   adapter is loaded and the next step begins. Slow answers [join it](carry-over.md).
6. Every 25 steps the state is saved, and every 50 the model is evaluated on new problems,
   including subtraction, which it never trains on.
7. After step 200 the final model is written to `runs/full/final/`.

## While it runs

```bash
turbo-rl ctl runs/full status
tensorboard --logdir runs/full/tensorboard
```

## When it is done

```bash
turbo-rl report runs/strict runs/full
```

The two runs differ in many ways, and their rewards are not measured on the same problems: this one
trains and evaluates on numbers one digit longer. To find out what one feature does for you, copy
the file, turn off that feature alone, and compare the two evaluations.

## Where to go from here

- Put in [your own tasks](tasks.md) and a bigger model.
- Look up any setting in the [config reference](../reference/config.md).
- Read the [known limits](../limits.md) before a long or expensive run.
