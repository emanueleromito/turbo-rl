# Status

Updated 2026-12-22. The numbers below come from `experiments/first-gpu-runs/code/make_report_assets.py`
(written to `experiments/first-gpu-runs/report/numbers.tex`).

## Done

- **Framework, milestones 1 to 6:** profiler (`turbo-rl profile`); synchronous core on one GPU
  (task adapters, reward guards, vLLM and transformers engines, GRPO loss, agreement check,
  evaluation); strict-mode scheduler (over-request, long queue, tail fill); multi-GPU with DDP
  and several machines (launcher, ZeroMQ messages, checkpoint and `--resume`); carry-over mode
  (several LoRA adapters served together, decoupled loss, version bound); adaptive prompt selector.
- **Tests:** CPU test suite, including a simulated two-machine run and a resume test. GPU tests in
  `tests/test_gpu.py` run on Modal.
- **First GPU runs** (`experiments/first-gpu-runs/`, Modal, report in `report/`): see below.
- **Not implemented:** W&B logging (`logging.wandb: true` raises), speculative decoding, moving
  requests between engines mid-decode.

## First GPU runs

| Run | Model | GPUs | Steps | s/step | Status |
|---|---|---|---|---|---|
| TRL pilot (arm A), 2 seeds | 0.6B | 1 L4 | 50 | 13.83, 13.75 | valid |
| turbo-rl strict, fp16 | 0.6B | 1 L4 | 50 | 14.78 | valid |
| turbo-rl strict, bf16 | 0.6B | 1 L4 | 0 | none | stopped by the agreement check (gap 0.0290, limit 0.02) |
| turbo-rl carry-over | 4B | 2 A100 | 15 | 18.1 | valid |
| TRL | 4B | 2 A100 | 15 | 29.1 | invalid |

- **0.6B on one L4:** turbo-rl was slower than the TRL pilot (ratio 0.93). Training takes almost as long as generation at this size, and engines were on average 0.51 full, so cutting the generation tail saves little.
- **bf16 run:** stopped by the agreement check before its first step, so the 0.6B turbo-rl run uses fp16 while the pilot uses bf16.
- **4B on two A100:** turbo-rl took 18.1 s per step.
- **4B TRL baseline is invalid:** all 120 of 120 groups had identical answers, because our launcher passed a fixed sampling seed to TRL's generation arguments (fixed in `scripts/train_trl.py`; its reward function now stops the run when all groups of a batch are identical). There is no valid speed comparison with TRL yet.
- No speed-up is shown. Held-out accuracy was not compared.
