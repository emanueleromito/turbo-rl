# Limits

## What the first runs do and do not show

- **No speed-up is shown.** The 0.6B comparison differs in precision (fp16 against the pilot's bf16) and possibly in other settings, and has one turbo-rl seed.
- **The 4B comparison has no valid baseline** (see `STATUS.md`). Even with one, turbo-rl skipping zero-variance groups would mix a saving in training work with the scheduling effect to be measured.
- **All runs are short** (15 or 50 steps). Held-out accuracy was not compared, so the pass criterion was not tested.
- **Not run:** a third arm A seed, carry-over on 0.6B, four-GPU arms, multi-machine runs, the one-GPU 4B pair.
- **NVML utilisation** only says a kernel was running, not that it did useful work.
- **The CPU tests missed the TRL seed bug**, because they do not use vLLM.

## Design limits

- **Little idle time to recover with short answers.** If slot fill is already high (above 80%), over-request and tail fill gain little; gains also shrink under light load in the literature. At 0.6B, training is about as long as generation.
- **One model per GPU.** The model must fit on one GPU beside its trainer share. Larger models need tensor-parallel inference and sharded training (not built). Fallbacks if memory is short: lower `rollout.engine_memory_fraction`, then LoRA.
- **Carry-over needs LoRA**, and trains on data up to `max_version_lag` weight versions old. Two adapters served together may slow the engine (not yet measured against the 15% limit).
- **Engine and trainer can disagree.** The agreement check stops the run above 0.02 nats; bf16 on Qwen3-0.6B gave 0.0290. Fallback: fp16.
- **A lost worker stops the run.** Restart with `--resume` from the last checkpoint (every 50 steps by default); no recovery without a restart.
- **Full fine-tuning on several machines** depends on network speed for gradient exchange. Fallback: LoRA.
- **vLLM is pinned** (Linux only); its in-process engine and LoRA APIs change between versions.
- **Not covered:** tool-using agents (environment start-up is a different bottleneck), mixture-of-experts specifics, custom kernels, a new RL algorithm.
- **Baselines:** TRL only. veRL's single-node setup is a separate effort.
- **Tasks come from `rlvr-taskgen`**, so its limits apply (wording unreviewed by native speakers in most languages); see that repository's `docs/LIMITS.md`.
