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

A first run on the CPU, with no GPU and no task package, is in
[docs/TUTORIAL.md](docs/TUTORIAL.md#a-first-run-on-the-cpu).

## Features

- Over-request and a long queue: slow prompts are delayed, never dropped.
- Tail fill: the backward pass starts on scored groups while the last answers decode.
- Groups with zero advantage are not forwarded (`train.train_zero_advantage` turns this off).
- Refill: replace zero-signal groups with new prompts (`rollout.refill`).
- Adaptive selector and pass-rate curriculum over (task, difficulty, language) buckets.
- Straggler stop for the longest answers (off by default).
- Loss variants: Dr.GRPO, DAPO Clip-Higher and overlong shaping, CISPO, SAPO, length penalty.
- Engine/trainer agreement check, and TIS/MIS/IcePop-style mismatch correction.
- Full fine-tuning, LoRA and QLoRA (`model.quantize: nf4`).
- Task sources: rlvr-taskgen (multilingual Reasoning Gym fork), a JSONL file, or a single-turn
  verifiers env.
- Launchers: local, ssh, slurm, external.
- Checkpoints that resume exactly in strict mode; automatic restart of lost workers.
- Live control API: pause, resume, checkpoint, stop, change a few keys (`turbo-rl ctl`).
- Logs: `steps.jsonl`, `eval.jsonl`, and optional W&B, TensorBoard, MLflow.
- Profiler: NVML at 20 Hz, GPU time split, slot fill, MFU; `turbo-rl profile` wraps other
  trainers.

## Docs

[docs/INDEX.md](docs/INDEX.md) maps questions to files. The main ones:
[TUTORIAL](docs/TUTORIAL.md), [ARCHITECTURE](docs/ARCHITECTURE.md), [CONFIG](docs/CONFIG.md),
[LIMITS](docs/LIMITS.md), [TODO](docs/TODO.md), [CONTRIBUTING](CONTRIBUTING.md).

## Evidence so far

One report: `experiments/first-gpu-runs/report/main.pdf`. The figures below come from
`experiments/first-gpu-runs/report/numbers.tex` and `tables/runs.tex`, written by
`experiments/first-gpu-runs/code/make_report_assets.py` from the run logs.

Setup: Qwen3-4B in thinking mode, LoRA rank 32, 2048 answer tokens, 8 prompts x 8 answers per
step, 15 steps, 2 x A100 80 GB, carry-over mode (`configs/big_carryover.yaml`). The TRL side is
TRL 1.20.0 GRPO with vLLM colocated.

| Run | s/step | Answer length (tokens) | Answer tokens per GPU-s | NVML util. % |
|---|---|---|---|---|
| turbo-rl, skips zero groups | 18.1 | 1040 | 1839 | 95 |
| turbo-rl, trains all groups | 24.9 | 1041 | 1338 | 93 |
| TRL, colocate | 31.1 | 1081 | 1110 | 93 |

- Step time ratio against TRL: 1.72x (skipping zero groups), 1.25x (training all groups).
- On average 81% of groups had zero variance; in 3 of the 15 steps all of them did. Skipping
  them is most of the gain: 7.7 answers forwarded per step instead of 49.2.
- turbo-rl GPU time: 74.5% generating, 19.6% training, 5.8% syncing, 0.06% idle; slot fill 0.82.
- Agreement gap before the first update: 0.0105 nats (bf16).

Caveats: each setting ran once, with one seed, for 15 steps, on one model size. There are no
error bars. The tasks were easy for the model, which favours skipping groups. Held-out accuracy
was not compared. NVML utilisation only shows that a kernel was running. The other TRL baselines
(`sleep`, `dapo`, `async`) and the two-machine path have not been run. See
[docs/LIMITS.md](docs/LIMITS.md).
