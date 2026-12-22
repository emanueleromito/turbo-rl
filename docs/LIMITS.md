# Limits

When answers are short and the engine's slots are already mostly full, over-request and tail fill
have little idle time to win back. The literature finds the same thing under light load. On small
models, where training takes about as long as generation, the gain is small.

The model has to fit on one GPU beside its trainer rank. Larger models would need tensor-parallel
inference and sharded training, which aren't built. If memory is tight, lower
`rollout.engine_memory_fraction` first and switch to LoRA second.

Carry-over mode requires LoRA, and it trains on data that can be up to `max_version_lag` weight
versions old. Serving two adapters at once may slow the engine down.

The engine and the trainer can disagree on log-probabilities. The agreement check stops the run
when the gap is above 0.02 nats, and bf16 on Qwen3-0.6B has been seen to exceed it; fp16 is the
way around that.

A lost worker stops the whole run, and there is no recovery short of restarting with `--resume`
from the last checkpoint (written every 50 steps by default). With full fine-tuning across
machines, gradient exchange depends on network speed, so LoRA is the better choice on slow links.

vLLM is pinned and only installed on Linux. Its in-process engine and LoRA APIs change between
versions, so upgrading it needs care.

NVML utilisation only shows that a kernel was running, not that it did useful work. The CPU tests
don't use vLLM, so anything specific to vLLM sampling is only caught by the GPU tests.

Tasks from `rlvr-taskgen` carry that repository's limits; most of its non-English wording hasn't
been reviewed by native speakers (see its `docs/LIMITS.md`).
