# Results

One report: `experiments/first-gpu-runs/report/main.pdf`. The figures below come from
`experiments/first-gpu-runs/report/numbers.tex` and `tables/runs.tex`, written by
`experiments/first-gpu-runs/code/make_report_assets.py` from the run logs.

## Qwen3-4B against TRL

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

## Caveats

Each setting ran once, with one seed, for 15 steps, on one model size. There are no
error bars. The tasks were easy for the model, which favours skipping groups. Held-out accuracy
was not compared. NVML utilisation only shows that a kernel was running. The other TRL baselines
(`sleep`, `dapo`, `async`) and the two-machine path have not been run. See
[Known limits](limits.md).
