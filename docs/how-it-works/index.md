# Overview

turbo-rl trains a language model with GRPO on tasks whose answers a program can check. Every GPU
holds one vLLM engine and one trainer rank, so the same code runs on one GPU or on many machines.
The model must fit on one GPU next to its share of the trainer. The goal is to keep each GPU busy
and to show where the time goes when it is not.

Out of scope: tool-using agents, multi-turn envs, mixture-of-experts models, separate generation
and training pools, and custom kernels. Every config key named here is listed with its default
in the [config reference](../reference/config.md).

## Components

| Component | Job | Code |
|---|---|---|
| Task source | Builds a problem from (task, seed, language, difficulty) and scores answers | `tasks/` |
| Training sampler | The fixed order of training problems; asks the selector which to keep | `tasks/base.py` |
| Selector | Optional: weights or gates task buckets by recent results | `selector.py` |
| Rollout engine | Generates answers: vLLM, or plain transformers (`hf`) for tests and CPU | `engine/` |
| Reward pool | CPU processes that score each answer as soon as it finishes | `rewards/` |
| Buffer | Token ids, engine log-probs, weight version and reward of each answer | `buffer.py` |
| Trainer | The GRPO update, full or LoRA/QLoRA, one DDP rank per GPU | `trainer/` |
| Scheduler | Builds a step: which prompts run, when the step closes, tail fill, weight sync | `scheduler.py` |
| Controller | The step loop: agreement check, eval, checkpoints, logs, control API, restarts | `controller.py` |
| Cluster | Workers, launchers and the ZeroMQ transport | `cluster/` |
| Profiler | Assigns every GPU-second to generating, training, syncing or idle | `profiler/` |

How the processes are laid out (`controller.make_backends`):

- **One GPU (or CPU) with `cluster.launcher: local`.** The engine and the trainer run inside the
  controller process. There are no workers and no network.
- **More than one GPU, or any other launcher.** There is one worker process per GPU. Each worker
  holds that GPU's engine, trainer rank and a local reward pool. The controller is a separate
  process with no model. It talks to the workers over ZeroMQ (TCP, msgpack), also on one machine.
  The trainer ranks form one PyTorch DDP job over NCCL.

The controller holds the step counter, the weight version, the long queue and the sampler. It
sends prompts and receives token ids, log-probs and rewards. Weights never cross the network.
DDP exchanges gradients (only adapter gradients with LoRA), and each engine copies its weights
from the trainer rank on its own GPU.

`ClusterEngine` spreads the answers of each group over the engines, in equal shares; the remainder
goes to the least-loaded ranks. So the answers of one group can come from several GPUs. Before an
update, `assign_ranks` gives each answer to the rank that generated it, unless that rank already
has more than its share. The per-rank counts then differ by at most one.

`rollout.prompts_per_step` is the global batch. It is split over the ranks, so the same config
trains on the same amount of data on any number of GPUs.
