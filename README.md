# turbo-rl

turbo-rl trains language models with GRPO on tasks whose answers a program can check. It is
built for small GPU budgets and records where every GPU-second goes.

Main ideas:

- **One GPU does both jobs.** Each GPU holds a vLLM engine and a trainer rank (PyTorch DDP). The
  same code runs on one GPU, on one machine, or on several machines.
- **Strict mode** (default) trains only on answers from the current weights. A step starts a few
  more prompts than it needs and closes when enough groups are scored. The slow prompts are
  cancelled and run later, together.
- **Carry-over mode** lets slow answers keep decoding. They join a later step, at most
  `train.max_version_lag` weight versions old, with an off-policy correction in the loss.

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
