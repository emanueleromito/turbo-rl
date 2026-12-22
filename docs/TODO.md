# To do

## Run (paid, ask first)

- [ ] Rerun the 4B TRL baseline on 2 GPUs with the fixed `scripts/train_trl.py`; then compare with turbo-rl (18.1 s/step).
- [ ] Third seed of arm A, and more turbo-rl seeds (one so far).
- [ ] Carry-over on 0.6B (arm C) and its strict-mode LoRA control.
- [ ] Four-GPU arms (A4, B2, B4) and one run on two real machines. Without a second machine with SSH access the multi-machine path is only tested by the simulated two-machine test.
- [ ] One-GPU 4B pair, since the 0.6B case leaves little idle time to recover.
- [ ] Compare held-out accuracy, so the pass criterion (at least 1.2 times faster to a target reward at equal held-out accuracy) can be tested.
- [ ] Two-adapter throughput test (`tests/test_gpu.py`): record the slowdown. Add the fallback (drain old answers before loading the new adapter) if it is over 15%; it is not in the code.
- [ ] Ablation ladder runs (sync, over-request and long queue, tail fill, carry-over, adaptive selector).
- [ ] Section 5 of the technical report from the generated assets once the runs above exist.

## Code

- [ ] W&B logging (`logging.wandb` raises `NotImplementedError`).
- [ ] bf16 on the 0.6B model: the agreement gap was 0.0290 against 0.02; decide the limit or the precision.
- [ ] Mid-decode request moving between engines, and speculative decoding (n-gram drafter from recent rollouts), if wanted.

## Report

- [ ] Zero-variance group skipping is a speed confound against TRL (81% of groups on average in the 4B run): turbo-rl does less training work. Measure TRL with the same groups skipped, or report both.
- [ ] Check every entry of `experiments/first-gpu-runs/report/refs.bib` against its arXiv page before publishing (authors were left out).
