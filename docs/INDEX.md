# Docs index

| Question | File |
|---|---|
| What is turbo-rl, and what has been measured? | [../README.md](../README.md) |
| How do I install it and make a first run (CPU or GPU)? | [TUTORIAL.md](TUTORIAL.md#a-first-run-on-the-cpu) |
| How do I use LoRA, QLoRA, carry-over, a loss variant, refill or the curriculum? | [TUTORIAL.md](TUTORIAL.md) |
| How do I train on my own JSONL file or a verifiers env? | [TUTORIAL.md](TUTORIAL.md#a-first-run-on-the-cpu), [TUTORIAL.md](TUTORIAL.md#train-on-a-verifiers-env) |
| How do I run on several machines (ssh, slurm, external)? | [TUTORIAL.md](TUTORIAL.md#several-machines) |
| How do I resume, restart, or control a running run? | [TUTORIAL.md](TUTORIAL.md#resume-and-restarts) |
| How do I compare with TRL? | [TUTORIAL.md](TUTORIAL.md#profiling-and-the-trl-comparison) |
| What does a config key do, and what is its default? | [CONFIG.md](CONFIG.md) |
| Which key combinations are refused? | [CONFIG.md](CONFIG.md#rules-across-keys) |
| What happens inside a step, in each mode? | [ARCHITECTURE.md](ARCHITECTURE.md) |
| How are weights synced, and what does the loss do? | [ARCHITECTURE.md](ARCHITECTURE.md#weight-sync) |
| What do the metrics in `steps.jsonl` and `summary.json` mean? | [ARCHITECTURE.md](ARCHITECTURE.md#measurement) |
| What does not work, or has not been measured? | [LIMITS.md](LIMITS.md) |
| What is planned? How would multi-turn envs work? | [TODO.md](TODO.md) |
| How do I run the tests and lint? Where do numbers in docs come from? | [../CONTRIBUTING.md](../CONTRIBUTING.md) |
| How are experiment reports built? | [../experiments/README.md](../experiments/README.md) |
| How is the pilot's own TRL run (arm A) reproduced? | [../configs/pilot_baseline.md](../configs/pilot_baseline.md) |
