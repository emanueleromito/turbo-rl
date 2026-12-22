# turbo-rl

RL post-training for language models on verifiable tasks (GRPO-style), built to waste as little
GPU time as possible on small budgets, with a built-in GPU-time profiler. Every GPU generates and
trains, so the same code runs on one GPU and on several machines. Docs: `docs/INDEX.md`.

    make install
    make test
    turbo-rl train configs/pilot_strict.yaml
    turbo-rl eval runs/<name>
    turbo-rl report runs/<name> [...]
    turbo-rl profile --name arm_a -- python train_grpo.py

`turbo-rl profile` wraps any command, samples NVML at 20 Hz and writes `gpu.jsonl` and
`summary.json` under `runs/<name>/`. Commands and config keys: `docs/REFERENCE.md`. First GPU
runs and what they showed: `docs/STATUS.md`.

The `rlvr-taskgen` task source is installed from a checkout (`uv pip install -e ../rlvr-taskgen`).
vLLM is installed on Linux only.
