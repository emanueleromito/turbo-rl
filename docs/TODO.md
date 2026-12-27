# To do

Planned and open work. What is built but not measured is listed in [LIMITS.md](LIMITS.md).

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

- [x] Importance-sampling correction for the engine/trainer mismatch, truncated or masked (TIS,
      MIS): `loss.mismatch: correct` and `loss.correction`.
- [x] Dynamic sampling: refill the batch when groups with zero advantage are dropped, so every
      step trains on a full batch (DAPO; OpenRLHF, NeMo-RL, prime-rl
      `constant_trainer_batch_size`). Built: `rollout.refill`.
- [x] Loss variants: Dr.GRPO, DAPO Clip-Higher and overlong shaping, CISPO, SAPO, IcePop,
      prompt-mean aggregation, a length penalty (`loss:`). Not built: an IPO trust region, MaxRL.
- [x] Staleness per token: mismatch KL per staleness bin, `loss.max_staleness`. An answer has one
      weight version, so the mask drops whole answers.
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
- [ ] Multi-turn tasks with tools, agents and sandboxes, and the Environments Hub (prime-rl with
      verifiers, verl, SkyRL, NeMo-RL). Single-turn verifiers envs are built
      (`tasks.source: verifiers`); the design for the rest is below.
- [ ] On-policy distillation and SFT distillation (prime-rl), and DPO.
- [ ] Ray, Kubernetes and SkyPilot launchers (verl, OpenRLHF, AReaL, NeMo-RL).
      `cluster.launcher: external` is a start: the workers can be started by any of them.
- [x] QLoRA (`model.quantize: nf4`): a 4-bit bitsandbytes base with a LoRA adapter. Tested on
      CPU with fakes; the engine/trainer gap is measured only by `tests/test_gpu.py`, not yet run.
- [ ] Several LoRA adapters trained at once (OpenRLHF, TRL, SkyRL). Not built: there is no small
      use for it here. One adapter per language would need an optimizer per adapter, routing
      each request to its adapter and grouping DDP by adapter, and the languages would no longer
      share what they learn. Serving two versions of one adapter, which carry-over needs, is built.
- [x] Fairer TRL baselines: `scripts/train_trl.py --baseline sleep|dapo|async`, Modal arms
      `big-trl-sleep`, `big-trl-dapo`, `big-trl-async`. Written, not yet run; only the
      default `colocate` baseline has a result (README).

## Design: multi-turn verifiers envs

Not built. Today `tasks/verifiers_env.py` refuses any env that is not a `SingleTurnEnv`, has tools,
or scores whole groups. Full support needs these pieces, in this order:

- [ ] Turn-by-turn rollouts. A rollout becomes a loop: generate, call the env's `env_response`
      (async) on the messages so far, append its messages, stop on `is_completed`, `max_turns` or
      the token budget. The engine has to keep a request alive across turns, so this lives in
      `engine/` and the controller, not in `tasks/`.
- [ ] Token-id continuity. Each turn continues from the token ids of the previous turns, not from
      a re-rendered chat template, so the trainer sees exactly the tokens the engine sampled.
      Env messages are tokenized once with the chat template and appended as ids.
- [ ] A loss mask over env tokens. Only model tokens get loss; env and tool tokens are context.
      Old log-probs and staleness are per model token.
- [ ] Tools. Pass `tool_defs` to the chat template, parse tool calls from the reply, run them in
      the env (sandboxes may be remote and slow), and add tool time to the rollout budget.
- [ ] Scoring on the full state: `trajectory`, `is_truncated` from the engine (today it is always
      False, so in eval a truncated reply can still score), and `reasoning_content` split from
      the think block instead of passing the raw reply.
- [ ] Group rewards and env-given advantages (`requires_group_rollouts`, `provides_advantages`):
      score a whole group at once in the reward pool, and let the env's advantages replace GRPO's.
- [ ] Few-shot and image prompts, which `Problem` cannot hold today.
