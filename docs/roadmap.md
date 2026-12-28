# Roadmap

What may come next, and what is already built. No dates: this is a small project. What is built but
not yet measured is under [Known limits](limits.md#not-measured).

## Next

| Item | Status |
|---|---|
| Run on two real machines | Code and the Modal arm `two-machines` are written; not run (needs a workspace allowing 16 GPUs) |
| QLoRA that passes the agreement check | Runs, but the gap is 0.0765 nats against a limit of 0.02 ([details](guides/lora.md#qlora)) |
| Fairer TRL comparisons: `sleep`, `dapo`, `async` | `scripts/train_trl.py --baseline ...` is written; not run |
| Multi-turn tasks with tools, agents and sandboxes | [Designed](design/multi-turn.md), not built. Single-turn verifiers envs work today |

## Later

**Bigger models and clusters**

- Tensor-parallel inference and sharded training, for models that don't fit on one GPU.
- Separate generation and training GPUs as an option: prefill/decode split, a router, several
  engine replicas (prime-rl, verl, slime).
- Mixture-of-experts models: expert and context parallelism, FP8, offloading, Megatron (prime-rl,
  verl, NeMo-RL, ROLL).
- Ray, Kubernetes and SkyPilot launchers (verl, OpenRLHF, AReaL, NeMo-RL). Any of them can already
  start the workers with `cluster.launcher: external`.

**Training methods**

- On-policy distillation and SFT distillation (prime-rl), and DPO.
- An IPO trust region and MaxRL.

**Speed**

- Speculative decoding with an n-gram drafter built from recent rollouts. Only vLLM's own drafter
  is wired in (`rollout.speculative_ngram_tokens`), and it sees only the request's own text.

**Operations**

- Checkpoints on S3 or GCS, sharded checkpoints, and carry-over checkpoints that keep the buffered
  answers instead of generating them again.
- SwanLab logging, a static HTML report, a dashboard with a token trace viewer, and heartbeats
  (verl, prime-rl).

## Not planned

- **Several LoRA adapters trained at once** (OpenRLHF, TRL, SkyRL). One adapter per language would
  need an optimizer per adapter and its own request routing and DDP grouping, and the languages
  would no longer share what they learn.
- **Moving requests between engines mid-decode.** Both engines would have to continue from given
  token ids, and one decode stream gains little from it.

## Built

| Feature | Where |
|---|---|
| Importance-sampling correction for the engine/trainer mismatch (TIS, MIS, IcePop) | [Loss and agreement](how-it-works/loss.md) |
| Dr.GRPO, DAPO Clip-Higher and overlong shaping, CISPO, SAPO, length penalty | [Loss variants](guides/loss-variants.md) |
| Mismatch KL per staleness bin, `loss.max_staleness` | [Loss and agreement](how-it-works/loss.md) |
| Refill (DAPO dynamic sampling) and a pass-rate curriculum | [Refill and curriculum](guides/refill-curriculum.md) |
| Exact resume in strict mode, background checkpoints, worker restarts | [Resume and restarts](guides/resume.md) |
| Live control API | [Control a running run](guides/control.md) |
| W&B, TensorBoard and MLflow logging | [Logging backends](guides/logging.md) |
| Evaluation pinned to one weight version | [Tasks, rewards and evaluation](how-it-works/tasks.md#evaluation) |
| QLoRA (does not pass the agreement check yet) | [LoRA and QLoRA](guides/lora.md#qlora) |
| Single-turn verifiers envs | [Train on a verifiers env](guides/verifiers.md) |
| Carry-over that serves one version at a time (`train.carryover_drain`) | [Carry-over mode](guides/carry-over.md) |
