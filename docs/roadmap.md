# Roadmap

What may come next, and what is already built. No dates: this is a small project. What is built but
not yet measured is under [Known limits](limits.md#not-measured).

## Next

| Item | Status |
|---|---|
| Run on two real machines | The code is written and tested on one machine only |
| QLoRA that passes the agreement check | Runs, but the gap is 0.0765 nats against a limit of 0.02 ([details](guides/lora.md#qlora)) |
| Multi-turn tasks with tools, agents and sandboxes | Designed, not built ([plan](#multi-turn-tasks)). Single-turn verifiers envs work today |

### Multi-turn tasks

Today a task is one prompt and one answer. In a multi-turn task the model answers, the environment
replies, and so on until the task is done, with or without tools. The plan, in order:

1. **Turns.** Generate, call the environment, add its messages, and stop when the task is done or a
   limit on turns or tokens is reached. The engine has to keep a request alive between turns.
2. **Same tokens.** Each turn continues from the token ids already sampled, not from a newly rendered
   chat, so the trainer sees exactly what the engine produced.
3. **Loss on the model's tokens only.** Text from the environment and from tools is context.
4. **Tools.** Read tool calls from the answer, run them in the environment, and count their time.
5. **Scoring the whole exchange**, including whether an answer was cut off.
6. **Group rewards**, for environments that score all answers to a prompt together.
7. **Few-shot and image prompts**, which a `Problem` cannot hold today.

## Later

**Bigger models and clusters**

- Tensor-parallel inference and sharded training, for models that don't fit on one GPU. Sharded
  checkpoints belong here: today every trainer rank holds the same full state and rank 0 saves it,
  so there is nothing to split.
- Separate generation and training GPUs as an option: prefill/decode split, a router, several
  engine replicas (prime-rl, verl, slime).
- Mixture-of-experts models: expert and context parallelism, FP8, offloading, Megatron (prime-rl,
  verl, NeMo-RL, ROLL).
- A Kubernetes launcher (verl, OpenRLHF, AReaL, NeMo-RL). Kubernetes can already start the
  workers with `cluster.launcher: external`.

**Training methods**

- On-policy distillation and SFT distillation (prime-rl), and DPO.
- An IPO trust region and MaxRL.

**Speed**

- Speculative decoding with an n-gram drafter built from recent rollouts. Only vLLM's own drafter
  is wired in (`rollout.speculative_ngram_tokens`), and it sees only the request's own text.

## Not planned

- **Several LoRA adapters trained at once** (OpenRLHF, TRL, SkyRL). One adapter per language would
  need an optimizer per adapter and its own request routing and DDP grouping, and the languages
  would no longer share what they learn.
- **Moving requests between engines mid-decode.** Both engines would have to continue from given
  token ids, and one decode stream gains little from it.

## Built

| Feature | Where |
|---|---|
| Importance-sampling correction for the engine/trainer mismatch (TIS, MIS, IcePop) | [How the model learns](guides/loss.md) |
| Dr.GRPO, DAPO Clip-Higher and overlong shaping, CISPO, SAPO, length penalty | [Loss variants](guides/loss-variants.md) |
| Mismatch KL per staleness bin, `loss.max_staleness` | [How the model learns](guides/loss.md) |
| Token budget per training micro-batch (`train.micro_batch_tokens`) | [How the model learns](guides/loss.md#settings-to-know) |
| Refill (DAPO dynamic sampling) and a pass-rate curriculum | [Choosing the problems](guides/prompts.md) |
| Exact resume in strict mode, background checkpoints, worker restarts | [Checkpoints and restarts](guides/resume.md) |
| Carry-over checkpoints that keep the buffered answers | [Checkpoints and restarts](guides/resume.md) |
| A copy of each checkpoint on S3 or GCS, and resume from it on a new machine | [Checkpoints and restarts](guides/resume.md#a-copy-on-s3-or-gcs) |
| Start or resume with the same command (`--resume auto`) | [Checkpoints and restarts](guides/resume.md#machines-that-can-be-taken-away) |
| Workers started on a Ray cluster | [Several GPUs and machines](guides/multi-machine.md#ray) |
| Workers started by a SkyPilot task | [Several GPUs and machines](guides/multi-machine.md#skypilot) |
| One command per machine for workers started by hand or another tool | [Several GPUs and machines](guides/multi-machine.md#anything-else) |
| Live control API | [Change a run while it trains](guides/control.md) |
| Heartbeat to a monitoring address | [Follow a run](guides/logging.md#be-told-when-a-run-stops) |
| W&B, TensorBoard, MLflow and SwanLab logging | [Follow a run](guides/logging.md) |
| Static HTML report with curves for one or more runs | [Follow a run](guides/logging.md) |
| Sampled answers and token probabilities in the HTML report | [Follow a run](guides/logging.md) |
| Read-only live dashboard on the local machine | [Follow a run](guides/logging.md#watch-runs-in-a-browser) |
| Sample of training and eval answers with their rewards | [Run files](reference/files.md#samplesjsonl) |
| Tokens and log-probs of the sampled answers | [Run files](reference/files.md#samplesjsonl) |
| Entropy estimate of the sampled answers in every step | [Run files](reference/files.md#stepsjsonl) |
| Evaluation pinned to one weight version | [Scoring and evaluation](guides/scoring.md#in-detail) |
| QLoRA (does not pass the agreement check yet) | [LoRA and QLoRA](guides/lora.md#qlora) |
| Single-turn verifiers envs | [Train on a verifiers env](guides/verifiers.md) |
| Carry-over that serves one version at a time (`train.carryover_drain`) | [Carry-over mode](guides/carry-over.md) |
