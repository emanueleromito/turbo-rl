# To do

- [x] W&B logging (`logging.wandb`; needs `wandb` installed).
- [x] A fallback for carry-over when serving two adapters at once slows the engine by more than
      15%: `train.carryover_drain` finishes the old answers before the new weights load.
      `tests/test_gpu.py` measures the slowdown and says whether to turn it on.
- [ ] Moving requests between engines mid-decode. Not built: both engines would have to continue
      from given token ids, and one decode stream gains little from it.
- [ ] Speculative decoding with an n-gram drafter built from recent rollouts. Only vLLM's own
      n-gram drafter is wired in (`rollout.speculative_ngram_tokens`); it looks up the request's
      own text, not other rollouts. A drafter over recent rollouts would need a custom vLLM
      speculator. Whether either helps is still to be measured on a GPU.
- [ ] Tensor-parallel inference and sharded training, for models that don't fit on one GPU.
- [ ] A run on two real machines. The Modal arm `two-machines` is written but has not run.

## Roadmap: features other frameworks have

Ordered by how much they would help someone with a small GPU budget. Ticked items are built.

- [ ] Importance-sampling correction for the engine/trainer mismatch, truncated or masked (TIS,
      MIS). TRL turns it on by default; OpenRLHF has it too.
- [x] Dynamic sampling: refill the batch when groups with zero advantage are dropped, so every
      step trains on a full batch (DAPO; OpenRLHF, NeMo-RL, prime-rl
      `constant_trainer_batch_size`). Built: `rollout.refill`.
- [ ] Loss variants: Dr.GRPO, DAPO Clip-Higher and overlong shaping, CISPO, SAPO, an IPO trust
      region, IcePop, MaxRL, prompt-mean aggregation, a length penalty (TRL, NeMo-RL, prime-rl).
- [ ] Staleness per token: record it, log the mismatch KL per staleness bin, mask what is too old
      (prime-rl `max_staleness`).
- [x] A pass-rate curriculum: a pool of problems by difficulty, admission gates, and the state
      kept in checkpoints (prime-rl). Built: `tasks.selector: curriculum`.
- [ ] Exact resume of the data position, queues and curriculum; asynchronous DCP checkpoints;
      skipping incomplete checkpoints; S3 or GCS storage; restarting lost workers on their own
      (prime-rl).
- [ ] More logging back ends: TensorBoard, MLflow, SwanLab, a `metrics.jsonl` monitor, a dashboard
      with a token trace viewer, heartbeats (verl, prime-rl). W&B is built.
- [ ] Online evaluation pinned to one policy version, with the base model evaluated first
      (prime-rl).
- [ ] A live control API: pause, resume, change the config, checkpoint on demand (prime-rl).
- [ ] Disaggregated placement as an option: separate prefill and decode, a router, several engine
      replicas (prime-rl, verl, slime).
- [ ] Mixture-of-experts models: expert and context parallelism, FP8, offloading, Megatron
      (prime-rl, verl, NeMo-RL, ROLL).
- [ ] Multi-turn tasks with tools, agents and sandboxes; verifiers environments and the
      Environments Hub (prime-rl with verifiers, verl, SkyRL, NeMo-RL).
- [ ] On-policy distillation and SFT distillation (prime-rl), and DPO.
- [ ] Ray, Kubernetes and SkyPilot launchers (verl, OpenRLHF, AReaL, NeMo-RL).
      `cluster.launcher: external` is a start: the workers can be started by any of them.
- [ ] QLoRA, and several LoRA adapters trained at once (OpenRLHF, TRL, SkyRL).
- [ ] A fairer TRL baseline: `AsyncGRPOTrainer` with `vllm_enable_sleep_mode`.
