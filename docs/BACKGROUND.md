# Background

Why turbo-rl is built the way it is. Numbers in the review are the papers' own and are not
comparable across papers (baselines and hardware differ). How the system works: [ARCHITECTURE.md](ARCHITECTURE.md).

## Literature review

Generating answers, not updating weights, takes most of the time in RL training of language models, and the literature groups the waste into seven problems.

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

| Problem | What the literature does | Decision here | Where in ARCHITECTURE.md |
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
