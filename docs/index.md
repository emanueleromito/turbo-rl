# turbo-rl

turbo-rl is a framework for training LLMs with GRPO. Its key features are generation and training on
the same GPU, steps that don't wait for the slowest answers, and a built-in profiler that shows where
the GPU time goes.

[![How a turbo-rl step runs: the CPU side picks prompts, scores answers and sends finished groups; each GPU holds a vLLM engine that writes the answers and a trainer that updates the weights and copies them back to the engine](assets/architecture.svg)](assets/architecture.svg)

[Guides](guides/index.md){ .md-button .md-button--primary }
[API reference](reference/index.md){ .md-button }

## Features

**Speed**

- **One GPU does both jobs.** A vLLM engine and a PyTorch trainer share each GPU. The same config
  runs on one card or on several.
- **No waiting for the slowest answers.** Each step [starts more prompts than it needs](guides/step.md)
  and closes when enough are done. The slow ones run later, together, and are never dropped.
- **Training starts early**, on the finished groups, while the last answers are being written.
- **[Carry-over mode](guides/carry-over.md)** lets slow answers go on through the update and join a
  later step.
- Groups that [teach nothing](guides/loss.md) are skipped, or [replaced](guides/prompts.md) with new
  prompts.

**Training**

- **[Your own tasks](guides/tasks.md)** from a Python class, a JSONL file or a verifiers env.
- **A check before the first update** that vLLM and the trainer
  [give the same probabilities](guides/agreement.md).
- Full fine-tuning and [LoRA](guides/lora.md). QLoRA is experimental.
- A [curriculum](guides/prompts.md) that pauses problems that are too easy or too hard.
- [Loss variants](guides/loss-variants.md): Dr.GRPO, DAPO, CISPO, SAPO, IcePop, length penalty.

**Long runs**

- **A profiler that is always on** and shows [where the GPU time goes](guides/gpu-time.md). It works
  on other trainers too.
- **[Exact resume](guides/resume.md)** in strict mode, and automatic restart of lost workers.
- [Pause, save, stop or change](guides/control.md) a run while it trains.
- [Logs](guides/logging.md) to files, W&B, TensorBoard, MLflow and SwanLab.
- [Several machines](guides/multi-machine.md) over SSH, Slurm, Ray, Kubernetes, SkyPilot or your own launcher.
