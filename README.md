# turbo-rl

RL post-training for language models on verifiable tasks, built to waste as little GPU time as
possible on small budgets, with a built-in GPU-time profiler. Design: `docs/DESIGN.md`.

    make install
    make test
    turbo-rl profile --name arm_a -- python train_grpo.py

`turbo-rl profile` wraps any command, samples NVML at 20 Hz and writes `gpu.jsonl` and
`summary.json` under `runs/<name>/`. `train`, `eval` and `report` are not implemented yet.

The `rlvr-taskgen` task source is installed from a checkout (`uv pip install -e ../rlvr-taskgen`).
vLLM is installed on Linux only.
