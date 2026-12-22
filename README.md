# turbo-rl

turbo-rl does RL post-training of language models on verifiable tasks with GRPO. It is meant for
small GPU budgets, keeps track of where every GPU-second goes, and runs the same code on one GPU
or on several machines, since every GPU both generates and trains. To get started, follow
[docs/TUTORIAL.md](docs/TUTORIAL.md).

## Key improvements

- **No waiting on the longest answer.** The engines over-request prompts and a step closes as soon
  as enough complete groups are scored. In strict mode the slow prompts are rerun together later,
  so training stays on-policy. In carry-over mode they keep decoding and join a later step, at
  most `max_version_lag` weight versions old.
- **Generation and training on the same GPUs.** Each GPU holds a vLLM engine and a trainer rank,
  and tail fill starts the backward pass on finished groups while the last answers are still
  being generated, without changing the update.
- **No compute on groups that teach nothing.** Groups whose answers all get the same reward have
  zero advantage, so they are skipped rather than run through forward and backward. An optional
  selector also samples less from task buckets where this happens often.
- **Correctness is checked rather than assumed.** Every answer records the weights that produced
  it, and the engine's log-probabilities are compared with the trainer's before the first update
  and on every step. A run stops if they drift apart.
- **Every GPU-second is accounted for.** A profiler samples NVML and splits the time into
  generating, training, syncing and idle, so a slow run shows where the time went.

On Qwen3-4B with two A100s, turbo-rl took 18.1 s per step against 31.1 s for TRL. With
zero-variance groups trained too, as TRL does, it took 24.9 s. These numbers come from single
15-step runs, and the details are in the
[report](experiments/first-gpu-runs/report/main.pdf).

    make install
    make test
    turbo-rl train configs/pilot_strict.yaml
    turbo-rl eval runs/<name>
    turbo-rl report runs/<name> [...]
    turbo-rl profile --name <name> -- <command>

`turbo-rl profile` wraps any command, samples NVML at 20 Hz and writes `gpu.jsonl` and
`summary.json` under `runs/<name>/`. Config keys and defaults are in `src/turbo_rl/config.py`, and
the docs start at `docs/INDEX.md`.

The `rlvr-taskgen` task source is installed from a checkout (`uv pip install -e ../rlvr-taskgen`).
vLLM is only installed on Linux.
