# Metrics

The profiler is always on. Engines report busy slots; trainers report forward and backward
intervals; a thread samples NVML utilisation and memory at 20 Hz. On several workers each one
profiles locally, and the controller merges the logs after correcting each clock by an offset
measured at start. NVML only says that a kernel was running, not that it did useful work.

| Metric | Definition |
|---|---|
| GPU time split | Share of time per GPU spent generating, training, syncing or idle |
| Slot fill | Mean busy decode slots over maximum slots, while generating |
| Bubble ratio | 1 minus total engine busy time over (engines x step duration), as in TailRoll |
| Step time | Wall-clock seconds per optimizer step |
| Time to target | Seconds until the 20-step mean training reward first reaches a value (`turbo-rl report --target`) |
| Zero-variance share | Share of groups where all answers scored the same (dropped groups included) |
| Lagged-token share | Share of trained tokens from an older weight version |
| Agreement gap | Mean absolute engine/trainer log-prob difference, in nats |
| Entropy estimate | Minus the mean engine log-prob of the sampled tokens, in nats, at the sampling temperature (`entropy_mean`) |
| GPU-hours | GPUs x wall-clock hours, start-up included |
| Trained tokens per second per GPU | In `summary.json` |
| Model FLOP/s, MFU | 2N FLOPs per generated token, 6N per trained token (4N with LoRA), N the parameter count, attention left out: a lower bound. MFU needs `logging.gpu_peak_tflops` |

Each `steps.jsonl` record also has `truncated_share`, `tail_filled_groups`, `stopped_answers`,
`dropped_zero_groups`, `refill_groups`, `cancelled_groups` and `stale_groups`. `summary.json` has
the run totals, `agreement_check_gap`, `reward_mean_last20`, the counters, `stopped_at_step`, the
seeds, the eval accuracy, `restarts`, the git commit, the NVML summary and the config.

`turbo-rl profile -- <command>` wraps any other command (a TRL run, for example) with the same NVML
sampler and wall clock, so baselines are measured with the same tool.
