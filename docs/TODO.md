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

Ordered by how much they would help someone with a small GPU budget. Ticked lines are built.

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
- [x] Exact resume of the data position, queues and random state, as named states in the
      checkpoint; skipping incomplete or damaged checkpoints (`cluster.keep_checkpoints`);
      checkpoints written in the background (`cluster.async_checkpoint`, a CPU copy, not DCP);
      restarting lost workers (`cluster.max_restarts`).
- [ ] Still open from the line above: S3 or GCS storage; keeping buffered carry-over answers in
      the checkpoint (they are generated again); sharded DCP checkpoints.
- [x] TensorBoard and MLflow logging (`logging.tensorboard`, `logging.mlflow`). `steps.jsonl`
      and `eval.jsonl` are the jsonl monitor.
- [ ] SwanLab, a static HTML report, a dashboard with a token trace viewer, heartbeats (verl,
      prime-rl).
- [x] Evaluation pinned to one weight version, recorded in `eval.jsonl`; `eval.at_start`
      evaluates the base model first.
- [x] A live control API: pause, resume, checkpoint, stop, change whitelisted keys
      (`control.enabled`, `turbo-rl ctl`).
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
