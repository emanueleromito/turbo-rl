# Limits

When answers are short and the engine's slots are already mostly full, over-request and tail fill
have little idle time to win back. The literature finds the same thing under light load. On small
models, where training takes about as long as generation, the gain is small. There is no fix for
this: there is simply less waiting to remove. `rollout.over_request: 1.0` and
`train.tail_fill: false` turn both off.

Straggler stopping, when turned on, cuts off up to 5% of the engine's slots per step, and the
answers it cuts are the long ones, so it leans training towards short answers. The same holds for
`drop_truncated`, which leaves answers that hit the token limit out of the loss. Both are counted
in `steps.jsonl` (`stopped_answers`, `truncated_share`); if they grow, raise
`rollout.max_new_tokens` or leave straggler stopping off, as it is by default.

The model has to fit on one GPU beside its trainer rank. Larger models would need tensor-parallel
inference and sharded training, which aren't built. If memory is tight, lower
`rollout.engine_memory_fraction` first and switch to LoRA second.

Carry-over mode trains on data that can be up to `max_version_lag` weight versions old. With LoRA,
two adapters are served at once while the old answers finish, which may slow the engine down.
`train.carryover_drain` avoids both problems at a cost: the engine finishes the old answers
before it loads the new weights, so it serves one version at a time and full fine-tuning works,
but it idles while the last answers finish. `tests/test_gpu.py` measures the two-adapter slowdown
and says whether draining is worth it.

The engine and the trainer can disagree on log-probabilities. The agreement check stops the run
when the gap is above `check.agreement_max_gap` (0.02 nats), and bf16 on Qwen3-0.6B has been seen
to exceed it. The trainer already computes log-probs in float32; what is left is bf16 rounding in
the two forward passes, which code can't remove. Use fp16 (`model.dtype`), raise the threshold
knowingly, or set `loss.mismatch: correct` to weight the loss instead. The correction is tested
on CPU only; its effect on a real vLLM run has not been measured.

With QLoRA (`model.quantize: nf4`) the engine serves the same 4-bit base by default, through vLLM's
bitsandbytes loader, so the gap still measures only the two forward passes. Whether vLLM's 4-bit
kernels give the same numbers as the trainer's has not been measured; `tests/test_gpu.py` does
it. With `model.engine_quantized: false` the engine serves the bf16 base while the trainer uses
the 4-bit one: the gap then also holds the quantization error, so it widens, and the check may
need a higher threshold. QLoRA needs the vLLM engine and a CUDA GPU.

A lost worker stops the whole run. With `cluster.max_restarts` the controller starts all
workers again and resumes from the last checkpoint (every `cluster.checkpoint_every_steps`, 50 by
default), so the steps since then are trained again. The default is 0: no restart. It restarts
the whole set of workers, not the lost one, and does not wait for a machine to come back: on
`ssh` or `slurm` the same hosts must still be reachable. A W&B run receives the repeated steps a
second time. Checkpoints are stored on the run dir's disk only; S3 or GCS is not built. With full
fine-tuning across machines, gradient exchange depends on
network speed, so LoRA is the better choice on slow links; that is the nature of exchanging full
gradients and can't be fixed here.

In carry-over mode a checkpoint does not hold answers already generated and waiting in the
buffer: their prompts go back in the queue and are generated again after a resume, so a resumed
carry-over run can differ from one that never stopped. Strict mode resumes exactly.

The control API changes config keys from the next step on. `set run.steps` to a step already
passed ends the run after the current step, without the final evaluation. Keys other than
`train.learning_rate` are not stored in the checkpoint.

The two-machine path has been tested on one machine only (workers over loopback, with fake `ssh`,
`srun` and `scontrol`). The Modal arm for two real machines is written but has not run.

vLLM is pinned and only installed on Linux. Its in-process engine and LoRA APIs change between
versions. `engine/vllm_compat.py` names every internal path the engine uses, checks them when the
engine starts and refuses other vLLM versions unless `TURBO_RL_VLLM_ANY_VERSION=1`, so an upgrade
fails at start with the path that moved, not in the middle of a run.

NVML utilisation only shows that a kernel was running, not that it did useful work.
`summary.json` also gives trained tokens per second per GPU and, from the parameter count, a lower
bound on model FLOP/s; with `logging.gpu_peak_tflops` set it gives MFU. These count 2N FLOPs per
token for generation and 6N for training (4N with LoRA), and leave out attention.

The TRL baselines are not yet measured. `--baseline async` (TRL's `AsyncGRPOTrainer`) differs
from turbo-rl in ways TRL does not let us turn off: it drops groups with zero spread before the
loss, packs a step by tokens, so a step can hold more answers than `prompts_per_step *
group_size`, masks tokens whose engine/trainer ratio is outside [0.5, 5], and cannot leave
truncated answers out. `compare_efficiency.py` counts its answers per step from TRL's log. It
runs on one trainer GPU beside one server GPU, so it is not a like-for-like GPU count.

The CPU tests don't use vLLM, so anything specific to vLLM sampling, speculative decoding or
adapter serving is only caught by the GPU tests. Speculative decoding uses vLLM's n-gram drafter,
which only looks at the request's own text.

Tasks from `rlvr-taskgen` carry that repository's limits; most of its non-English wording hasn't
been reviewed by native speakers (see its `docs/LIMITS.md`). Some difficulty levels fail to
generate for a few tasks; `scripts/check_difficulty.py` lists them.
