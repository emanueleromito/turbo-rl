# Design document: RL post-training framework for small GPU budgets

21 dic 2026 · @Emanuele

## Summary

The framework trains language models of any size with reinforcement learning on tasks a program can check, on anything from one GPU to several machines. Its purpose is to waste as little GPU time as possible at every scale, starting with the smallest, and to show where the time goes.

The published systems were measured on 4 to 4,096 accelerators. Their main technique, giving generation and training separate GPU pools, needs spare GPUs that a small budget does not have. This design instead makes every GPU do both jobs, so the same code runs on one GPU and on a cluster. It rests on five choices:

- **Keep the generation batch full.** A step ends when enough answers are done, and slow answers are deferred or carried over instead of blocking it.
- **Fill the tail with training.** When few answers are still generating, the same GPUs start computing gradients on the finished ones.
- **Do not generate answers that teach nothing.** Sampling moves away from task buckets where every answer gets the same score.
- **Make correctness measurable.** Every token records which weights produced it, and the framework checks that the generation engine and the trainer agree on probabilities.
- **Make evaluation leak-free by construction.** Tasks come from seeds, and evaluation seeds are reserved before training starts.

The deliverables are a Python library, a built-in GPU-time profiler, and a benchmark report against existing libraries on the same hardware.

## Goals and non-goals

**Goals**

1. Run GRPO-style training on one GPU, and scale to several GPUs and several machines with a config change only.
2. Report, for every training step, how each GPU-second was spent: generating, training, syncing weights, or idle.
3. Reach a target reward in less wall-clock time than TRL’s co-located mode on the same hardware. The acceptance threshold is 1.2 times faster on one GPU, at equal held-out accuracy.
4. Guarantee that evaluation problems were never seen in training, in any language.
5. Support matched runs that differ in one factor only, such as prompt language, with identical problems and order.

**Non-goals**

- Dedicated generation-only and training-only GPU pools. Every GPU does both jobs at every scale.
- Tool-using agents with sandboxes. Their bottleneck is environment start-up, a different problem.
- Special handling for mixture-of-experts models. Model size itself is not limited. Version 1 needs the model to fit on one GPU beside its trainer share; larger models need tensor-parallel inference and sharded training, planned after version 1.
- A new RL algorithm. The framework runs GRPO and its published corrections.
- Custom GPU kernels in the first version.

## Literature review

Generating answers, not updating weights, takes most of the time in RL training of language models, and the literature groups the waste into seven problems. The numbers below are the papers’ own and are not comparable across papers, because baselines and hardware differ.

### 1. Generation dominates the step

A baseline measured in [RollPacker](https://arxiv.org/pdf/2509.21009) (veRL, Qwen2.5-14B, 32 H800 GPUs) spends 66 to 72% of each step on rollout, 5 to 13% on reward and 21 to 23% on training. Other papers report higher shares: about 80% in [Seer](https://arxiv.org/pdf/2511.14617v2) and above 90% in [APRIL](https://arxiv.org/pdf/2509.18521).

### 2. A few long answers hold up the batch

Answer lengths are long-tailed. [DARTS](https://arxiv.org/pdf/2605.30859) reports tails 5 to 10 times the median length. A synchronous step waits for the longest answer, so engines sit mostly empty near the end. Three kinds of fix exist:

- **Reorder.** RollPacker’s tail batching launches more prompts than needed, keeps the first to finish, and queues the slow ones into dedicated long rounds. Training stays on-policy because only sample order changes.
- **Cut and resume.** APRIL requests twice the needed answers (512 for 256), stops when enough finish, and resumes the rest next step. The cost is off-policy data: about 40% of tokens in later steps come from earlier weights.
- **Act during decoding.** [TailRoll](https://arxiv.org/html/2611.22206) moves requests from busy to idle engines mid-generation and stops a straggler once most of its group has finished. It found that knowing answer lengths in advance barely helps: an oracle dispatcher finished within 0.2% of the default one.

### 3. Generation and training wait for each other

In a synchronous loop, training GPUs idle during generation and the reverse. [AReaL](https://arxiv.org/pdf/2505.24298) runs both continuously on separate GPU pools and bounds how old the data may be with one parameter. [Laminar](https://arxiv.org/abs/2510.12633) and [CoRoll](https://arxiv.org/pdf/2612.16393) refine this at larger scale.

Two findings limit how far this transfers to a small budget. The [Hugging Face comparison of 16 libraries](https://huggingface.co/blog/async-rl-training-landscape) notes that overlap needs separate pools, and that sharing GPUs saves hardware but cannot overlap the phases. TailRoll shows that asynchrony hides idle time from the trainer without removing it: its measured idle share rose from 0.171 to 0.265 as allowed staleness grew.

The [DeepSeek-V4.1-Flash report](https://arxiv.org/pdf/2609.19969) describes a middle path: rollout and training share the same devices in time slices, with a fixed cap on samples in flight.

### 4. Old data destabilises training

Any scheme that reuses or overlaps work trains on data from older weights. AReaL reports that plain PPO degrades under staleness and that a decoupled objective largely recovers it. CoRoll argues that switching weights in the middle of an answer is the harmful case, and that each answer should stay on one version. In its tests, the mid-answer approach peaked and then regressed.

The Hugging Face comparison lists three defences: reject samples from old versions, bound the version gap, or correct with importance sampling.

### 5. The generation engine and the trainer disagree

Fast inference engines and training code can assign different probabilities to the same tokens under the same weights. [A diagnosis paper](https://arxiv.org/html/2605.14220v1) shows this mismatch alone can collapse training. [Another](https://arxiv.org/pdf/2510.26788) reports that FP16 arithmetic shrinks it by about 24 times compared with BF16. An [AI21 engineering post](https://www.ai21.com/blog/vllm-cuda-integer-overflow/) describes catching a kernel bug with a simple check: compare both sides’ log-probabilities before any update.

### 6. Many answers teach nothing

GRPO compares answers within a group. If all answers to a prompt score the same, the group gives no learning signal. [GRESO](https://arxiv.org/abs/2506.02177) observes that such prompts tend to stay uninformative and skips them before generation, reporting up to 2.4 times faster rollout. [Rollout replay](https://arxiv.org/pdf/2506.05316) takes the other route and reuses recent answers.

### 7. Token-by-token decoding is slow

Speculative decoding drafts several tokens and lets the model verify them, without changing its output distribution. [NVIDIA’s NeMo RL integration](https://arxiv.org/abs/2604.26779) reports 1.8 times rollout throughput at 8B scale. [DAS](https://arxiv.org/pdf/2511.13841) builds the drafter from recent rollouts instead of a second model. [NgramRL](https://arxiv.org/pdf/2610.32881) points out why that matters: a neural drafter takes GPU memory and cannot track weights that change every step.

### Outside this design’s scope

- **Environment waits.** With tool-using agents, GPUs idle on sandbox start-up and code execution ([RollArt](https://arxiv.org/html/2512.22560), [Amazon’s environment-bubble study](https://www.amazon.science/publications/characterizing-and-provisioning-the-environment-bubble-in-agentic-rl-llm-rollout)). Code checkers for procedural tasks run in milliseconds.
- **Classic RL.** In robotics and games the simulator is the bottleneck, solved by running it on the GPU ([PufferLib](https://rlj.cs.umass.edu/2025/papers/Paper151.html), [PureJaxRL](https://github.com/luchris429/purejaxrl)). That fix does not apply when the environment step is text generation.

### Published methods at a glance

| Method | Idea | Reported gain | Tested on |
| --- | --- | --- | --- |
| [RollPacker](https://arxiv.org/pdf/2509.21009) | Tail batching, stream trainer | 2.03 to 2.56x end to end vs veRL | Up to 128 H800, 7B to 32B |
| [APRIL](https://arxiv.org/pdf/2509.18521) | Over-request, cut, resume | +22.5% throughput on average | 8 GPUs, one node, 4B to 8B |
| [TailRoll](https://arxiv.org/html/2611.22206) | Rebalance and stop during decode | 24 to 34% less rollout time | 4 to 8 engines, 14B to 32B |
| [AReaL](https://arxiv.org/pdf/2505.24298) | Separate pools, bounded staleness | Up to 2.77x less training time | 16 to 48 nodes of 8 H800 |
| [CoRoll](https://arxiv.org/pdf/2612.16393) | Several weight versions per batch | Up to 2.90x Laminar’s throughput | 8 to 64 GPUs, 2B to 8B |
| [JigsawRL](https://arxiv.org/abs/2604.23838) | Multiplex pipelines | Up to 1.85x veRL | 4 to 64 H100/A100 |
| [GRESO](https://arxiv.org/abs/2506.02177) | Skip uninformative prompts | Up to 2.4x rollout, 2.0x total | 1.5B to 32B |
| [NeMo RL speculative decoding](https://arxiv.org/abs/2604.26779) | Draft and verify tokens | 1.8x rollout throughput | 8B |

### What is missing

The one- to four-GPU case has no dedicated study in what was reviewed. The [rollout-efficiency survey](https://arxiv.org/pdf/2609.25463) lists 43 methods, and the hardware it reports for them ranges from 4 to 4,096 accelerators. It also names two open problems this design takes up at small scale: choosing the tail action per answer instead of fixing one method, and a controller that picks mechanisms from the observed workload.

One warning from the same sources: gains shrink under light load. CoRoll roughly matches its baseline (1.01 times) at small batch sizes.

## From problems to design decisions

Each problem in the review maps to one decision in this design, and three published techniques are deliberately left out.

| Problem | What the literature does | Decision here | Section |
| --- | --- | --- | --- |
| Long answers hold up the batch | Tail batching, partial rollouts, mid-decode rebalancing | A step closes when enough groups finish; unfinished answers carry over | Rollout engine |
| Generation and training wait for each other | Separate GPU pools running asynchronously | One shared pool; GPUs switch to training as the tail thins | GPU scheduling |
| Old data destabilises training | Staleness bound, decoupled objective, one version per answer | On-policy by default; each answer stays on one weight version; bounded staleness as an option | Staleness and correctness |
| Engine and trainer disagree | Higher precision, trainer-side recomputation, sanity checks | Agreement check at start-up and on every step, with an alarm threshold | Staleness and correctness |
| Answers that teach nothing | Skip prompts with no reward variance | Track variance per task bucket and shift sampling, since procedural prompts never repeat | Tasks, rewards and evaluation |
| Slow decoding | Speculative decoding with learned or n-gram drafters | Deferred to a later version; the n-gram kind is the candidate | Rollout engine |
| No visibility into waste | Ad hoc profiling per paper | A profiler is part of the core and runs by default | Measurement |

**Left out on purpose**

- Separate generation and training pools. One shared pool at every scale means the framework behaves the same on one GPU and on many.
- Predicting answer length before generation, because TailRoll measured almost no benefit from perfect prediction.
- A cluster orchestrator such as Ray. The Hugging Face comparison judges it worthwhile mainly for runs of 64 or more GPUs.

## Architecture

Six components form one loop, and the two that need a GPU share a single pool instead of owning separate ones.

*Diagram: Generation and training share one GPU pool (architecture · 6 components, 1 shared GPU pool)*

Data flow for one training step\
GPU pool, 1+ machines\
Task generator · seeded, split-safe\
Prompt selector · skips dead buckets\
Rollout engine · batch kept full\
Reward workers · CPU code checkers\
Trajectory buffer · tagged by version\
Trainer · GRPO update\
prompts\
finished answers\
scored groups\
new weights\
Profiler: every GPU-second logged as generate, train, sync or idle

Prompts flow to the engine, finished answers go to CPU checkers, scored groups feed the trainer, and new weights return to the engine. Every GPU hosts one engine replica and one trainer rank, and a scheduler decides when each runs.

- **Task generator.** Builds a problem from a task name, a seed and a language, and owns the checker for it.
- **Prompt selector.** Chooses which task buckets to sample, based on recent reward variance.
- **Rollout engine.** An inference engine (vLLM first) running in the same process group as the trainer.
- **Reward workers.** A pool of CPU processes that score each answer as soon as it finishes.
- **Trajectory buffer.** Holds tokens, sampling log-probabilities, weight version and reward for every answer.
- **Trainer.** A PyTorch GRPO update, with LoRA adapters as the default.
- **Scheduler and profiler.** Assign GPUs to roles and record what every GPU did.

Orchestration is plain Python: asyncio for requests, one worker process per GPU, and a small message layer between machines.

## Rollout engine

The engine’s job is to keep its decode batch full for the whole step, because an under-filled batch is the main source of idle time in the literature.

**Step closes on count, not on a fixed set.** The engine holds a constant number of requests in flight. A training step closes when the required number of complete groups has finished. This follows the in-flight cap described in the DeepSeek-V4.1-Flash report and the over-request idea in APRIL and RollPacker.

**Unfinished answers carry over.** What happens to requests still running when a step closes depends on the mode (see GPU scheduling). In strict mode their prompts move to a long queue and rerun together later. In carry-over mode they keep decoding and join a later batch. APRIL measured about 40% of later-step tokens coming from earlier weights with this approach, so carry-over is tied to the correction rules in the next section.

**Each answer stays on one weight version.** With LoRA training, the old adapter stays loaded until the answers that started on it finish, and new requests use the new adapter. This applies CoRoll’s principle (consistency per answer, not per engine) without custom kernels. If serving two adapters costs more than 15% of single-adapter throughput in the milestone 5 test, carry-over mode instead drains old answers before loading the new adapter.

**Groups share their prompt.** The G answers to one prompt reuse the same prefix cache. On several GPUs, siblings of one group are spread across engines so the group finishes in parallel, as TailRoll recommends.

**Stragglers can be stopped.** A rule, off by default, stops an answer once most of its group has finished and it has passed a minimum length. Its loss is masked after the last token. TailRoll uses 3 of 4 siblings and 128 tokens, and caps stops at 5% of concurrency. Answers that hit the token limit are always left out of the loss.

**One engine per GPU.** Scaling up adds engine replicas, on the same machine or on others, behind one dispatcher. Moving requests between engines mid-decode is left for later.

**Deferred.** Speculative decoding is not in the first version. If added, the drafter would be built from recent rollouts (as in DAS and NgramRL), since a neural drafter costs GPU memory a small budget lacks.

## GPU scheduling

Every GPU runs one worker process that holds both an engine replica and a trainer rank, so no GPU is reserved for a single role. The trainer ranks form one distributed training job (PyTorch DDP over NCCL), which means the model is trained across all GPUs in the pool.

The framework has two modes. Strict mode is the default.

|  | Strict mode | Carry-over mode |
| --- | --- | --- |
| Data | Fully on-policy | Up to one weight version old |
| Works with | Full fine-tuning and LoRA | LoRA only |
| In-flight requests | 1.25 times the step’s requirement | 1.5 times the step’s requirement |
| When a step closes | Slow prompts move to a long queue | Running answers keep decoding |
| Training starts | When the tail thins (see below) | As soon as a batch is ready |
| Generation during the update | Paused | Continues on the same GPUs |

**Strict mode, in order**

1. The dispatcher launches 1.25 times the prompts the step needs, each with G answers.
2. The step keeps the first groups to finish. Prompts whose groups are still running are cancelled and moved to the long queue.
3. When the long queue holds one full step of prompts, the next step runs them together with no over-request. Slow prompts are therefore delayed, never dropped, so the data is not biased toward short answers. This is RollPacker’s tail batching.
4. Once half of the needed groups are scored and fewer than half of the engine’s slots are busy, trainer ranks start computing gradients on finished groups. Gradients accumulate, and the single optimizer step happens after the last group arrives. This is RollPacker’s stream trainer, and it keeps the update identical to a normal on-policy step.
5. New weights are copied into each engine inside its own GPU, then the next step starts.

**Carry-over mode, in order**

1. Engines hold 1.5 times the step’s requirement in flight at all times.
2. When enough groups are scored, the trainer updates while engines keep decoding.
3. The new adapter is loaded beside the old one. Running answers finish on the old adapter, and new requests use the new one.
4. A group older than one version at training time is dropped and its prompt is re-queued.

**Memory split.** Each engine may use 45% of its GPU’s memory, and the trainer rank uses the rest. Both values are configurable.

**No orchestrator.** On one machine, worker processes are started with Python multiprocessing. Across machines they are started over SSH or Slurm. Rank 0 also runs the controller.

## Running on several machines

The worker-per-GPU design extends to several machines without a second architecture: each machine runs one worker per GPU, and all workers join one training job.

- **Weights never travel over the network.** DDP keeps every trainer rank identical by exchanging gradients. Each engine then copies weights from the trainer rank on its own GPU. With LoRA, only adapter gradients are exchanged.
- **Messages.** The controller on rank 0 talks to workers over ZeroMQ. Prompts go out, and finished answers come back as token ids, log-probabilities and rewards.
- **Scoring stays local.** Each machine runs its own reward process pool.
- **Balanced batches.** Each rank trains on answers generated on its own GPU. The controller moves answers between ranks only to even out the counts.
- **One queue, one counter.** The long queue, the step counter and the weight version live in the controller.
- **Launch.** Workers start from a hosts file over SSH, or under Slurm with `srun`. All machines need the same package version, the same model path and passwordless SSH between them.
- **Failures.** A lost worker stops the run. The framework saves a checkpoint every 50 steps (weights, optimizer, queues, random state, step) and restarts from it with `--resume`. Surviving a failure without a restart is not in version 1.
- **Profiler.** Each worker logs locally. Timestamps are corrected with a clock offset measured at start, and the controller merges the logs at the end.

**Known cost.** With full fine-tuning, gradient exchange depends on network speed. The sign is a training share of step time on two machines more than 1.5 times the single-machine share. The fallback is LoRA, which shrinks the exchange to adapter gradients.

## Staleness and correctness

The training objective never depends on the engine’s probabilities for fresh data, which removes engine and trainer disagreement from the default path.

**What is recorded.** Every answer stores its token ids, the engine’s log-probability for each sampled token, the weight version that produced it, and its reward.

**Fresh data (version lag 0).** There is one optimizer step per batch. The policy ratio compares the trainer’s current log-probabilities with a detached copy of the same values, so it equals 1 at the update and the engine’s numbers are not used. This matches TRL’s GRPO loss with a single iteration.

**Lagged data (version lag 1, carry-over mode only).** The loss follows the decoupled objective AReaL uses:

```latex
L = -\,\mathbb{E}\left[\, w \cdot \min\big(r A,\ \mathrm{clip}(r,\,1-\epsilon,\,1+\epsilon)\,A\big) \right],\quad r = \frac{\pi_\theta}{\pi_{\mathrm{prox}}},\quad w = \min\!\left(\frac{\pi_{\mathrm{prox}}}{\pi_{\mathrm{behav}}},\ 2\right)
```

Here the proximal policy is the trainer’s weights before the update, and the behaviour policy is the engine’s recorded log-probabilities. Epsilon is 0.2. The weight w is computed per token and detached.

**Staleness bound.** The maximum version lag is 1. Older groups are dropped and their prompts re-queued. The profiler reports the share of lagged tokens per step.

**Agreement check.** Before the first update, the framework generates 64 answers and compares engine and trainer log-probabilities on the sampled tokens. The run stops with an error if the mean absolute difference exceeds 0.02 nats. The same statistic is logged every step, with a warning above the same threshold.

**Sampling settings.** Temperature is 1.0 with no top-p or top-k truncation, because truncation makes the sampled distribution differ from the one being trained.

**Precision.** Both sides run in BF16 by default, matching the pilot. An FP16 option exists for runs where the agreement check fails.

**Reproducibility.** Every run logs its config, seeds, package versions and git commit. Sampling is seeded per request from the run seed, the step and the prompt index.

## Tasks, rewards and evaluation

Tasks are procedural: a task name, a seed and a language fully determine a problem, and the framework uses that to make leaks impossible instead of merely unlikely.

**Task source.** A task source exposes two functions: build a problem from (task, seed, language, difficulty), and score an answer. The first adapter wraps `rlvr-taskgen`. A second adapter loads a fixed dataset from a JSONL file.

**Splits.**

- Training seeds are drawn from 0 to 999,999,999.
- Evaluation seeds start at 1,000,000,000. The training sampler raises an error if asked for one.
- Held-out tasks are listed in the config. The training sampler refuses them in every language.
- External benchmarks, such as GSM8K-X, are loaded through the JSONL adapter and never used for training.

**Matched runs.** With `matched: true`, the sequence of (task, seed, difficulty) is fixed by the run seed alone, so runs that differ only in language see the same problems in the same order. The prompt selector is forced off in matched runs. Batch composition can still differ slightly between runs, because over-requesting depends on timing; the profiler logs the exact prompts used per step.

**Reward guards.** The reward is the checker’s score passed through a chain of guards. The defaults reproduce the multilingual pilot:

1. Score only the text inside the `<answer>` tag.
2. Add 0.1 for a well-formed reply.
3. Pay out only if at least 50 characters of working come before the answer tag.
4. Exclude replies that hit the token limit from the loss.

**Prompt selector.** Procedural prompts never repeat, so GRESO’s per-prompt history does not apply. The selector works on buckets of (task, difficulty, language) instead:

- For each bucket it keeps a moving average of the share of groups where every answer scored the same (smoothing factor 0.1).
- A bucket’s sampling weight is 1 minus that share, with a floor of 0.1 so every bucket is still revisited.
- The selector is off by default and enabled with `selector: adaptive`.

**Reward workers.** Answers are scored in a process pool as they finish, with a 5 second timeout per answer. A timeout scores 0 and is counted in the logs.

**Evaluation.** Every 50 steps, and at the end, the framework evaluates with greedy decoding on a fixed set: 100 evaluation seeds per training task, 100 per held-out task, and each configured benchmark. Results are reported per language.

## Measurement

The profiler is part of the core loop and always on, because the framework’s claim is about where GPU time goes.

**Two data sources.** The engine reports its busy slots every 100 ms, and the trainer reports the start and end of each forward and backward pass. A background thread also samples NVML utilization and memory at 20 Hz as an independent cross-check.

**Metrics**

| Metric | Definition |
| --- | --- |
| GPU time split | Share of each step spent generating, training, syncing weights, or idle, per GPU |
| Slot fill | Mean busy decode slots divided by maximum slots, while generating |
| Bubble ratio | 1 minus total engine busy time divided by (engines times step duration), as in TailRoll |
| Tokens per second | Generated tokens divided by wall-clock time |
| Step time | Wall-clock seconds per optimizer step |
| Time to target | Wall-clock time until the 20-step mean training reward first reaches a set value |
| Zero-variance share | Share of groups where every answer scored the same |
| Lagged-token share | Share of trained tokens from an older weight version |
| Engine-trainer gap | Mean absolute log-probability difference, in nats |
| GPU-hours | GPUs times wall-clock hours, including start-up |

**Profiling other tools.** `turbo-rl profile -- <command>` wraps any training command with the NVML sampler and a wall clock. This is how the TRL baseline is measured with the same instrument.

**Outputs.** Each run writes `steps.jsonl`, `gpu.jsonl`, `eval.jsonl` and `summary.json` under `runs/<name>/`. Weights & Biases logging is optional.

**Ablation ladder.** Each mechanism is one config flag, switched on in this order so its marginal gain is visible:

1. Plain synchronous loop.
2. Add over-request and the long queue.
3. Add tail-fill training.
4. Switch to carry-over mode.
5. Add the adaptive prompt selector.

## Validation experiment and technical report

One small experiment tests the framework’s claim: the multilingual RL training from the `rlvr-taskgen` pilot is run with and without the framework, on the same hardware, and the results go into a LaTeX technical report.

### Experiment

**Question.** Does the framework reach the pilot’s reward in less wall-clock time, with the same held-out accuracy?

**Setup, copied from the pilot.** Qwen3-0.6B base model, GRPO, one NVIDIA L4 on Modal, the mixed-language training arm, evaluation on unseen seeds, on the 10 held-out tasks and on GSM8K-X. All hyperparameters, the step count and the token limit are read from the pilot’s `train_grpo.py` in `rlvr-taskgen` and used unchanged in every arm.

**Arms**

| Arm | System | GPUs | Seeds |
| --- | --- | --- | --- |
| A | The pilot’s TRL script, unchanged | 1 | 3 |
| B | Framework, strict mode | 1 | 3 |
| C | Framework, carry-over mode | 1 | 3 |
| A4 | The pilot’s TRL script, launched on 4 GPUs | 4 | 1 |
| B2 | Framework, strict mode | 2 | 1 |
| B4 | Framework, strict mode | 4 | 1 |

Carry-over mode needs LoRA. If the pilot does full fine-tuning, arm C uses LoRA (rank 32) and one extra strict-mode LoRA run is added as its control.

**Multi-machine arm.** Arm B is also run once on two machines with the same GPU type. If no second machine with SSH access is available, the multi-machine path is validated by the simulated two-machine test only, and the report says so.

**Fairness rules**

- Same model, task seeds, reward guards, sampling settings and Modal image in every arm.
- The prompt selector and the straggler stop rule stay off.
- Arm A is measured with `turbo-rl profile`, so all arms share one instrument.
- Model download and start-up time are reported separately from training time.
- A run that takes more than twice the pilot’s duration is stopped and reported as failed.

**Measures.** The primary measure is time to target, where the target is arm A’s mean training reward over its last 20 steps. Secondary measures are held-out accuracy per language, tokens per second, the GPU time split, and GPU-hours.

**Pass criterion.** Arm B is at least 1.2 times faster than arm A on the primary measure, and its held-out accuracy is within one standard deviation of arm A’s across seeds. The report states the outcome whichever way it falls.

### Technical report

**Format.** The report is written in LaTeX and uses the same template as the multilingual RL report. The coding agent copies the preamble and style files from that report’s folder in `rlvr-taskgen`. If it is not found, the fallback is the `article` class, 11 pt, single column, with `natbib`.

**Location and build**

- Each experiment lives in `experiments/<slug>/`, with `code/` and `report/`, as in `rlvr-taskgen`. The first is `experiments/first-gpu-runs/`.
- `report/main.tex`, `report/refs.bib`, and `report/numbers.tex` (generated macros for numbers in the prose).
- `report/figures/` holds PDF figures and `report/tables/` holds generated `.tex` tables.
- `code/make_report_assets.py` reads `runs/*/summary.json`, `steps.jsonl` and `eval.jsonl`, and writes every figure and table. No number in the report is typed by hand.
- `make report` runs the asset script and then `latexmk -pdf`.

**Sections**

1. Introduction: the small-budget gap and the claim.
2. Background: where GPU time goes in RL post-training, from the literature review above.
3. System design: the two modes, correctness checks, and the profiler.
4. Experimental setup: the arms and fairness rules above.
5. Results: speed, quality, GPU time split, scaling to 4 GPUs, and the ablation ladder.
6. Limitations.
7. Reproducibility: commit, configs, seeds, and the command for each arm.

**Figures and tables**

| Item | Content |
| --- | --- |
| Figure 1 | Training reward against wall-clock time for arms A, B and C, mean and standard deviation over seeds |
| Figure 2 | Stacked GPU time split per arm |
| Figure 3 | Decode slot fill during one step, arm A against arm B |
| Figure 4 | Speed-up against number of GPUs, for the framework and for TRL |
| Table 1 | Setup and hyperparameters |
| Table 2 | Main results: time to target, held-out accuracy, tokens per second, GPU-hours |
| Table 3 | Ablation ladder |

**Writing order.** Sections 1 to 4, 6 and 7 are drafted while the code is built. Section 5 is written only from the generated assets after the runs finish. Target length is 6 to 8 pages.

## Implementation specification

The framework is a standalone Python package named `turbo-rl` (imported in Python as turbo\_rl), in its own repository, with `rlvr-taskgen` as an optional dependency.

**Stack**

- Python 3.11 or later, packaged with `uv`, Apache-2.0 licence.
- Required: `torch`, `transformers`, `peft`, `vllm`, `pydantic`, `pyyaml`, `pynvml`, `typer`.
- Optional extras: `rlvr-taskgen` (tasks), `wandb` (logging), `matplotlib` (report figures), `trl` (baseline and loss-equivalence test).
- vLLM is pinned to the latest stable release at implementation time. Its in-process engine and LoRA loading APIs change between versions, so the coding agent reads the current vLLM documentation and uses TRL’s co-located vLLM integration as the reference.

**Repository layout**

```text
turbo-rl/
  pyproject.toml
  Makefile
  README.md
  docs/DESIGN.md              # this document
  configs/
    pilot_baseline.md         # exact command for arm A
    pilot_strict.yaml         # arm B
    pilot_carryover.yaml      # arm C
  src/turbo_rl/
    cli.py                    # train, eval, profile, report
    config.py                 # pydantic config models
    controller.py             # step loop for both modes
    scheduler.py              # over-request, long queue, tail-fill trigger
    buffer.py                 # trajectory buffer, version tags
    selector.py               # bucket-level prompt selector
    eval.py
    engine/base.py            # Engine protocol
    engine/hf.py              # transformers backend (tests, CPU)
    engine/vllm.py            # vLLM backend
    trainer/loss.py           # GRPO and decoupled objective
    trainer/ddp.py            # ranks, gradient accumulation, weight sync
    tasks/base.py             # TaskSource protocol, seed splits
    tasks/rlvr_taskgen.py
    tasks/jsonl.py
    rewards/guards.py
    rewards/pool.py
    profiler/events.py
    profiler/nvml.py
    profiler/summary.py
  scripts/
    modal_run.py              # launches one arm on Modal
    train_trl.py              # TRL baseline with the same config
    compare_efficiency.py     # GPU efficiency of finished runs
  experiments/<slug>/
    code/make_report_assets.py
    report/
  tests/
```

**Core interfaces**

```python
@dataclass(frozen=True)
class Problem:
    task: str
    seed: int
    language: str
    difficulty: int
    prompt: str

class TaskSource(Protocol):
    def tasks(self) -> list[str]: ...
    def build(self, task: str, seed: int, language: str, difficulty: int) -> Problem: ...
    def score(self, problem: Problem, answer: str) -> float: ...

@dataclass
class Rollout:
    problem: Problem
    group_id: int
    token_ids: list[int]
    logprobs: list[float]      # engine side, per sampled token
    text: str
    version: int               # weight version that generated it
    finish_reason: str         # 'stop' | 'length' | 'cancelled'
    reward: float | None = None
    in_loss: bool = True

class Engine(Protocol):
    max_slots: int
    async def generate(self, problem: Problem, n: int, group_id: int, seed: int) -> list[Rollout]: ...
    def cancel(self, group_id: int) -> None: ...
    def busy_slots(self) -> int: ...
    def load_weights(self, version: int, weights) -> None: ...
    def unload_version(self, version: int) -> None: ...

class RewardGuard(Protocol):
    def __call__(self, rollout: Rollout, score: float) -> tuple[float, bool]: ...
    # returns (reward, include_in_loss)
```

**Config file.** One YAML file per run, validated by pydantic. These are the framework defaults; the pilot configs override model, steps and hyperparameters with the pilot’s values.

```yaml
run:
  name: example
  seed: 0
  steps: 200
  output_dir: runs
model:
  name: Qwen/Qwen3-0.6B
  dtype: bf16                 # bf16 | fp16
  lora: {enabled: false, rank: 32, alpha: 64}
mode: strict                  # strict | carryover
rollout:
  backend: vllm               # vllm | hf
  group_size: 8
  prompts_per_step: 32
  max_new_tokens: 1024
  temperature: 1.0
  over_request: 1.25          # 1.5 in carryover mode
  long_queue: true
  straggler_stop: false
  engine_memory_fraction: 0.45
train:
  learning_rate: 1.0e-6
  clip_epsilon: 0.2
  tail_fill: true
  max_version_lag: 1          # used in carryover mode only
  is_weight_cap: 2.0
tasks:
  source: rlvr_taskgen
  languages: [en, it, de]
  held_out_tasks: []
  matched: false
  selector: off               # off | adaptive
rewards:
  guards: [answer_tag, format_bonus, min_working, drop_truncated]
  format_bonus: 0.1
  min_working_chars: 50
  timeout_seconds: 5
eval:
  every_steps: 50
  seeds_per_task: 100
  benchmarks: []
check:
  agreement_samples: 64
  agreement_max_gap: 0.02
logging:
  wandb: false
```

**Command line**

- `turbo-rl train <config.yaml>` runs training on all visible GPUs.
- `turbo-rl eval <run_dir>` re-runs evaluation for a saved run.
- `turbo-rl profile -- <command>` measures any other training command.
- `turbo-rl report <run_dir> [...]` prints the summary table for one or more runs.

**Tests**

- Seed splits: the training sampler raises on an evaluation seed and on a held-out task.
- Reward guards: each guard on hand-written replies, including the pilot’s failure case of an answer with no working.
- Loss: on a fixed batch, the fresh-data loss equals TRL’s GRPO loss to within 1e-5.
- Scheduler: with a fake engine of scripted latencies, every prompt is trained on exactly once and none is dropped.
- Profiler: the four time shares sum to 100% per GPU per step.
- Smoke test on CPU: three steps with the `hf` backend and a tiny random model.
- GPU test: five steps of Qwen3-0.6B on one GPU, with the agreement check passing.

**Additions for several machines**

- Dependency: `pyzmq`.
- Files: `cluster/launcher.py` (starts workers locally, over SSH or under Slurm), `cluster/transport.py` (controller-worker messages) and `cluster/checkpoint.py`, all under `src/turbo_rl/`.
- Commands: `turbo-rl worker --controller <host:port> --gpu <index>` runs one worker, and `turbo-rl train <config.yaml> --resume <run_dir>` restarts from the last checkpoint.
- Simulated two-machine test: two worker groups on one host talk over TCP loopback for three steps with the `hf` backend.
- Resume test: a run stopped at step 2 and resumed ends with the same weights as an uninterrupted run.

```yaml
cluster:
  launcher: local             # local | ssh | slurm
  hosts_file: null            # one host per line, for ssh
  controller_port: 5555
  checkpoint_every_steps: 50
```

## Milestones

The work is built in eight steps, each with a check that must pass before the next one starts.

1. **Baseline and profiler.** Build `turbo-rl profile` and run arm A once. Done when the pilot’s run has a GPU time split and a summary file.
2. **Synchronous core on one GPU.** Task adapter, reward guards, both engine backends, the GRPO loss, the agreement check and evaluation. Done when the loss-equivalence test passes and a full run ends within 5% of arm A’s final reward.
3. **Strict-mode scheduler.** Over-request, the long queue and tail-fill training. Done when the scheduler test passes and slot fill is higher than in milestone 2 on the same config.
4. **Multiple GPUs.** One worker per GPU with DDP training. Done when 2-GPU and 4-GPU runs finish, and gradients on a fixed batch match the single-GPU gradients to within 1e-4. Then several machines: the launcher, the message layer and checkpoint-resume, done when the simulated two-machine test and the resume test pass.
5. **Carry-over mode.** Two adapters served together, the decoupled loss and the version bound. Done when a full run finishes and the two-adapter throughput test is recorded.
6. **Prompt selector.** Done when its unit tests pass and one adaptive run completes.
7. **Validation experiment.** Run every arm in the table above. Done when all `summary.json` files exist.
8. **Technical report.** Generate assets, write section 5, build the PDF. Done when `make report` succeeds from a clean checkout.

## Decisions and risks

No design question is left open: each point below is settled, and each risk has a sign to watch for and a fallback fixed in advance.

**Decisions**

| Point | Decision | Reason |
| --- | --- | --- |
| Name | `turbo-rl` for the repository and command, turbo\_rl for the Python import | Chosen by the author |
| Default mode | Strict | On-policy, works with any fine-tuning method |
| Fine-tuning | Full fine-tuning by default; LoRA required for carry-over | Simplest default; adapters make two versions cheap |
| Inference engine | vLLM, plus a transformers backend for tests | vLLM is what TRL and most reviewed systems use |
| Training across GPUs | PyTorch DDP, one rank per GPU | Standard, and every GPU both generates and trains |
| Updates per batch | One | Keeps the engine’s probabilities out of the fresh-data loss |
| Staleness bound | One version | APRIL saw no need beyond five; one is the cautious start |
| Prompt selector | Off by default | It changes the data, so it must be an explicit choice |
| Straggler stop | Off by default | Same reason |
| Speculative decoding | Not in version 1 | Largest engineering cost of the reviewed techniques |
| Precision | BF16, FP16 as an option | Matches the pilot |
| Benchmark hardware | NVIDIA L4 on Modal, 1, 2 and 4 GPUs | Same hardware as the pilot |
| Other baselines | TRL only in the first report | veRL’s single-node setup is a separate effort |
| Where this document lives | `docs/DESIGN.md` in the repository | The coding agent reads it from there |

**Risks and fallbacks**

| Risk | Sign | Fallback |
| --- | --- | --- |
| Little idle time to recover with short answers | Arm A’s slot fill is already above 80% | Report the result as is, and add one A/B pair with Qwen3-4B and a 4,096-token limit |
| Engine and trainer do not fit on one GPU | Out-of-memory error at start-up | Lower the engine share to 0.30, then enable LoRA, then unload the engine during updates |
| Two adapters slow the engine | Throughput drops more than 15% | Drain old answers before loading the new adapter |
| vLLM API changes | Engine tests fail after an upgrade | Stay on the pinned version; the transformers backend keeps the other tests running |
| Four L4s are not available in one container | Modal rejects the request | Use the largest same-model multi-GPU machine offered and state it in the report |
| Engine and trainer disagree | Agreement check above 0.02 nats | Switch to FP16; if it persists, stop and file the reproduction |
| Multi-GPU arms have one seed | By design, to limit cost | Stated as a limitation in the report |

## References

The first group was read in full or in large part. The second group was read only as an abstract or excerpt, so claims taken from it should be checked against the full paper before they are cited in the report.

**Read in full or in large part**

- [RollPacker: Mitigating Long-Tail Rollouts for Fast, Synchronous RL Post-Training](https://arxiv.org/pdf/2509.21009)
- [APRIL: Active Partial Rollouts in Reinforcement Learning to Tame Long-tail Generation](https://arxiv.org/pdf/2509.18521)
- [TailRoll: Tail-Aware Rollout Acceleration for RL-Based LLM Post-Training](https://arxiv.org/html/2611.22206) (first third of the page)
- [AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](https://arxiv.org/pdf/2505.24298)
- [CoRoll: Fast and Memory-Efficient Mixed-Version Rollout for Asynchronous RL Post-Training](https://arxiv.org/pdf/2612.16393)
- [Rollout Efficiency in Reinforcement Learning for Reasoning Large Language Models: A Taxonomy and Future Directions](https://arxiv.org/pdf/2609.25463)
- [Keep the Tokens Flowing: Lessons from 16 Open-Source RL Libraries](https://huggingface.co/blog/async-rl-training-landscape)

**Read as abstract or excerpt**

- [Laminar: A Scalable Asynchronous RL Post-Training Framework](https://arxiv.org/abs/2510.12633)
- [Seer: Online Context Learning for Fast Synchronous LLM Reinforcement Learning](https://arxiv.org/pdf/2511.14617v2)
- [DARTS: Distribution-Aware Active Rollout Trajectory Shaping](https://arxiv.org/pdf/2605.30859)
- [JigsawRL: Assembling RL Pipelines for Efficient LLM Post-Training](https://arxiv.org/abs/2604.23838)
- [DeepSeek-V4.1-Flash technical report](https://arxiv.org/pdf/2609.19969), section on asynchronous post-training infrastructure
- [Diagnosing Training Inference Mismatch in LLM Reinforcement Learning](https://arxiv.org/html/2605.14220v1)
- [Defeating the Training-Inference Mismatch via FP16](https://arxiv.org/pdf/2510.26788)
- [How a 32-bit Overflow Corrupted a vLLM CUDA Kernel](https://www.ai21.com/blog/vllm-cuda-integer-overflow/) (AI21)
- [Act Only When It Pays: Efficient RL for LLM Reasoning via Selective Rollouts](https://arxiv.org/abs/2506.02177) (GRESO)
- [Improving Data Efficiency for LLM Reinforcement Fine-tuning Through Difficulty-targeted Online Data Selection and Rollout Replay](https://arxiv.org/pdf/2506.05316)
- [Accelerating RL Post-Training Rollouts via System-Integrated Speculative Decoding](https://arxiv.org/abs/2604.26779)
- [Beat the Long Tail: Distribution-Aware Speculative Decoding for RL Training](https://arxiv.org/pdf/2511.13841) (DAS)
- [NgramRL: Rollout-Aware N-gram Speculative Decoding](https://arxiv.org/pdf/2610.32881)
- [RollArt: Disaggregated Multi-Task Agentic RL Training at Scale](https://arxiv.org/html/2512.22560)
- [Characterizing and provisioning the environment bubble in agentic-RL LLM rollout](https://www.amazon.science/publications/characterizing-and-provisioning-the-environment-bubble-in-agentic-rl-llm-rollout)
- [A Survey on RLOps for Large Language Models](https://arxiv.org/pdf/2611.23357)
- [No GPU left behind: Unlocking Efficiency with Co-located vLLM in TRL](https://huggingface.co/blog/vllm-colocate)
- [Async-GRPO: open, fast and performant](https://developers.redhat.com/articles/2025/04/05/async-grpo-open-fast-and-performant) (Red Hat)
- [PufferLib 2.0: Reinforcement Learning at 1M steps/s](https://rlj.cs.umass.edu/2025/papers/Paper151.html)
- [PureJaxRL](https://github.com/luchris429/purejaxrl)
