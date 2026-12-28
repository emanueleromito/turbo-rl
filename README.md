<p align="center">
  <img src="docs/assets/logo.svg" alt="turbo-rl logo" width="140">
</p>

<h1 align="center">turbo-rl</h1>

<p align="center">
  <strong>Keep your GPUs busy.</strong><br>
  turbo-rl is a GPU-optimized framework for training LLMs with GRPO.
</p>

<p align="center">
  <a href="https://github.com/emanueleromito/turbo-rl/actions/workflows/docs.yml"><img src="https://github.com/emanueleromito/turbo-rl/actions/workflows/docs.yml/badge.svg?branch=main" alt="Docs build"></a>
  <a href="https://emanueleromito.github.io/turbo-rl/"><img src="https://img.shields.io/badge/docs-emanueleromito.github.io%2Fturbo--rl-5B4CF5" alt="Documentation"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-5B4CF5" alt="Python 3.11 or newer">
  <img src="https://img.shields.io/badge/vLLM-0.35.0-5B4CF5" alt="vLLM 0.35.0">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-lightgrey" alt="License: Apache-2.0"></a>
</p>

<p align="center">
  <a href="https://emanueleromito.github.io/turbo-rl/">Documentation</a> ·
  <a href="https://emanueleromito.github.io/turbo-rl/getting-started/first-run/">Quickstart</a> ·
  <a href="https://emanueleromito.github.io/turbo-rl/how-it-works/">How it works</a> ·
  <a href="https://emanueleromito.github.io/turbo-rl/results/">Results</a> ·
  <a href="https://emanueleromito.github.io/turbo-rl/limits/">Known limits</a> ·
  <a href="https://emanueleromito.github.io/turbo-rl/roadmap/">Roadmap</a>
</p>

---

## Why turbo-rl

In GRPO the model writes several answers to each prompt, a program scores them, and the model trains on the scores. Most of the time goes into writing the answers, and a few long ones hold up the whole step. While they finish, most of the GPU has nothing to do.

turbo-rl fills that time. Generation (vLLM) and training (PyTorch) share each GPU, so the same code runs on one card or on several, and a step doesn't wait for its slowest answers. Groups where every answer got the same score teach the model nothing, so they are not trained on.

It also measures itself. A profiler is always on and splits every GPU-second into generating, training, syncing or idle, so you can see what you are paying for. The same profiler can wrap other trainers, which is how we compare with TRL.

On Qwen3-4B with two A100s, a step took 18.1 s against 31.1 s for TRL. That is one run per setting, one seed and 15 steps, and most of the gain comes from skipping the groups with no signal. [Results](#result-so-far) has the table.

## How it works

1. **Start more prompts than needed.** Each prompt gets a group of answers, and each answer is scored as soon as it is done.
2. **Start training early.** When half the groups are scored, the backward pass begins on the finished groups while the last ones are still being written.
3. **Close the step.** Once enough groups are scored, the step ends. The slow prompts are not lost: they run later, together.
4. **Update and sync.** The new weights go straight into the vLLM engine on the same GPU.

That is strict mode, the default, where the model only trains on answers from its current weights. In carry-over mode the slow answers keep going and join a later step, with a correction in the loss because they come from slightly older weights.

Before the first update, turbo-rl also checks that vLLM and the trainer give the same probabilities for the same tokens, and stops if they don't. [How it works](https://emanueleromito.github.io/turbo-rl/how-it-works/) in the docs goes through each part.

## Install

    make install                       # Python 3.12 venv in .venv, package and dev tools
    uv pip install -e ../rlvr-taskgen  # default task source, from a checkout next to this one

vLLM installs on Linux only. Without it, `rollout.backend: hf` runs on the CPU.

## Quickstart

    turbo-rl train configs/pilot_strict.yaml       # uses every visible GPU
    turbo-rl report runs/<name>                    # step time, GPU time split, reward
    turbo-rl eval runs/<name>                      # evaluate final/ again

A first run without a GPU: [First run on the CPU](https://emanueleromito.github.io/turbo-rl/getting-started/first-run/).

## Documentation

**<https://emanueleromito.github.io/turbo-rl/>**

- [Getting started](https://emanueleromito.github.io/turbo-rl/getting-started/installation/)
- [Guides](https://emanueleromito.github.io/turbo-rl/guides/lora/): LoRA and QLoRA, carry-over, loss variants, several machines, resume
- [How it works](https://emanueleromito.github.io/turbo-rl/how-it-works/)
- [Config reference](https://emanueleromito.github.io/turbo-rl/reference/config/)
- [Known limits](https://emanueleromito.github.io/turbo-rl/limits/)
- [Roadmap](https://emanueleromito.github.io/turbo-rl/roadmap/)

## Result so far

Qwen3-4B, LoRA, 2 x A100 80 GB, carry-over mode, against TRL 1.20.0 GRPO with vLLM colocated:

| Run | s/step | Answer length (tokens) | Answer tokens per GPU-s | NVML util. % |
|---|---|---|---|---|
| turbo-rl, skips zero groups | 18.1 | 1040 | 1839 | 95 |
| turbo-rl, trains all groups | 24.9 | 1041 | 1338 | 93 |
| TRL, colocate | 31.1 | 1081 | 1110 | 93 |

That is 1.72x faster per step, or 1.25x when turbo-rl also trains the groups that carry no signal.
Each setting ran once: one seed, 15 steps, one model size, and held-out accuracy was not compared.
[Setup and caveats](https://emanueleromito.github.io/turbo-rl/results/).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[Apache-2.0](LICENSE)
