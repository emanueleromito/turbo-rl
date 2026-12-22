# turbo-rl

turbo-rl does RL post-training of language models on verifiable tasks with GRPO. It is meant for
small GPU budgets, keeps track of where every GPU-second goes, and runs the same code on one GPU
or on several machines, since every GPU both generates and trains. To get started, follow
[docs/TUTORIAL.md](docs/TUTORIAL.md).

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
