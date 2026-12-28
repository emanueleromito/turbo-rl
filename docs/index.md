![turbo-rl logo](assets/logo.svg){ width="110" }

# turbo-rl

turbo-rl is a GPU-optimized framework for training LLMs with GRPO, on tasks whose answers a program
can check. A built-in profiler records where every GPU-second goes.

Main ideas:

- **One GPU does both jobs.** Each GPU holds a vLLM engine and a trainer rank (PyTorch DDP). The
  same code runs on one GPU, on one machine, or on several machines.
- **Strict mode** (default) trains only on answers from the current weights. A step starts a few
  more prompts than it needs and closes when enough groups are scored. The slow prompts are
  cancelled and run later, together.
- **Carry-over mode** lets slow answers keep decoding. They join a later step, at most
  `train.max_version_lag` weight versions old, with an off-policy correction in the loss.

[Get started](getting-started/installation.md){ .md-button .md-button--primary }
[Known limits](limits.md){ .md-button }
[Roadmap](roadmap.md){ .md-button }

## Result so far

On Qwen3-4B with 2 x A100 80 GB, a step took 18.1 s against 31.1 s for TRL (1.72x), or 24.9 s
(1.25x) when turbo-rl also trains the groups that carry no signal. This is one run per setting: one
seed, 15 steps. [Full table and caveats](results.md).

## Features

- Over-request and a long queue: slow prompts are delayed, never dropped.
- Tail fill: the backward pass starts on scored groups while the last answers decode.
- Groups with zero advantage are not forwarded (`train.train_zero_advantage` turns this off).
- Refill: replace zero-signal groups with new prompts (`rollout.refill`).
- Adaptive selector and pass-rate curriculum over (task, difficulty, language) buckets.
- Straggler stop for the longest answers (off by default).
- Loss variants: Dr.GRPO, DAPO Clip-Higher and overlong shaping, CISPO, SAPO, length penalty.
- Engine/trainer agreement check, and TIS/MIS/IcePop-style mismatch correction.
- Full fine-tuning and LoRA; QLoRA is experimental (`model.quantize: nf4`).
- Task sources: rlvr-taskgen (multilingual Reasoning Gym fork), a JSONL file, or a single-turn
  verifiers env.
- Launchers: local, ssh, slurm, external.
- Checkpoints that resume exactly in strict mode; automatic restart of lost workers.
- Live control API: pause, resume, checkpoint, stop, change a few keys (`turbo-rl ctl`).
- Logs: `steps.jsonl`, `eval.jsonl`, and optional W&B, TensorBoard, MLflow.
- Profiler: NVML at 20 Hz, GPU time split, slot fill, MFU; `turbo-rl profile` wraps other
  trainers.
