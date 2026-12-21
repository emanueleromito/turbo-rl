# Arm A: the pilot baseline

Arm A is the pilot's own GRPO run (TRL 1.20.0, vLLM colocate), unchanged, wrapped in
`turbo-rl profile`. It costs money: run it only after an explicit OK.

## Command

From the turbo-rl checkout, with rlvr-taskgen checked out next to it (`../rlvr-taskgen`):

    modal run --detach scripts/modal_run.py --arm A --seed 1

Inside the container this runs (`<snapshot>` is the pinned model download, `<rt>` is
`/root/rlvr-taskgen/experiments/multilingual-rl/code`):

    turbo-rl profile --name armA-s1 --output-dir /vol/runs -- \
      python <rt>/train_grpo.py --model <snapshot> --out /vol/runs/armA-s1/train \
        --arm multi --max-steps 200 --n-items 240 --seed 42 \
        --min-reasoning-chars 50 --mask-truncated --train-seed 1

then the pilot's three evals on `/vol/runs/armA-s1/train/model`, as its `modal_train.py` runs them:

    python <rt>/eval_lang_gap.py --lid /vol/lid.176.bin --model ... --out .../eval \
      --n 30 --languages all --seed 42 --max-tokens 1024
    python <rt>/eval_lang_gap.py --lid /vol/lid.176.bin --model ... --out .../eval_heldout \
      --n 30 --languages all --tasks heldout --seed 42 --max-tokens 1024
    python <rt>/eval_gsm8kx.py --data /vol/gsm8kx --model ... --out .../eval_gsm8kx \
      --n 250 --seed 42 --max-tokens 1024

Eval prerequisites: `lid.176.bin` is downloaded to the volume on first use; `eval_gsm8kx.py`
downloads GSM8K-X and GSM8K at pinned revisions into `--data` itself. Nothing to upload by hand.

First GPU check (cheaper, run before any arm):

    modal run --detach scripts/modal_run.py --arm gpu-test

## Results

    modal volume get turbo-rl-runs /runs/armA-s1 _local/modal_runs

`/runs/armA-s1/` holds `gpu.jsonl` and `summary.json` (the profiler, training only), `train/`
(`train_rows.jsonl`, `rewards.jsonl`, `log_history.json`), `eval/`, `eval_heldout/`,
`eval_gsm8kx/` and `times.json` (`startup_s` = model download, `train_s`, `lid_download_s` and one
`<eval>_s` per eval, kept apart so start-up and eval time never count as training). The weights are
deleted after the evals, as in the pilot.

## Pilot values and where they were read

Read from rlvr-taskgen @ `fe3576f`, `experiments/multilingual-rl/code/`.

| Value | Setting | Source |
|---|---|---|
| Model | `Qwen/Qwen3-0.6B-Base` @ `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` | `modal_train.py` `BASE` |
| GPU | one L4 | `modal_train.py` `GPU` |
| Image | debian_slim py3.12, `vllm==0.35.0`, `trl==1.20.0`, `fasttext-wheel==0.9.2` | `modal_train.py` `image` |
| Allocator | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | `modal_train.py` `run` |
| Arm | `multi` (round-robin over each task's languages) | experiment choice, `train_grpo.py` `arm_rows` |
| Steps | 200 | `modal_train.py` `main(steps=200)` |
| Items per task | 240 | `modal_train.py` `main(n_items=240)` |
| Problem seed | 42 | `modal_train.py` `main(seed=42)` |
| Training seed | per run (`--seed` of `modal_run.py`) | `train_grpo.py` `--train-seed` |
| Min reasoning chars | 50 | passed on the command line (default 0 in both files) |
| Mask truncated | on | passed on the command line (default off) |
| Training tasks | chain_sum, products, gcd, prime_factorization, fraction_simplification, simple_equations, time_intervals, maze, spiral_matrix, isomorphic_strings | `eval_lang_gap.py` `DEFAULT_TASKS` |
| Held-out tasks | lcm, count_primes, number_filtering, polynomial_multiplication, advanced_geometry, binary_matrix, rotate_matrix, largest_island, palindrome_generation, string_insertion | `eval_lang_gap.py` `HELD_OUT_TASKS` |
| Learning rate | 2e-6, constant with 10 warm-up steps | `train_grpo.py` `--lr`, `GRPOConfig` |
| Group size | 8 | `train_grpo.py` `--num-generations` |
| Prompts per step | 8 | `train_grpo.py` `--prompts-per-step` |
| Micro-batch | 8 completions | `train_grpo.py` `--micro-batch` |
| Max completion length (training) | 512 tokens | `train_grpo.py` `--max-completion-length` |
| Format reward | 0.1 | `train_grpo.py` `--format-reward` |
| Temperature | 1.0 | `train_grpo.py` `GRPOConfig` |
| vLLM memory | 0.3 of the GPU | `train_grpo.py` `--vllm-gpu-memory` |
| vLLM max model length | 4096 | `train_grpo.py` `GRPOConfig(vllm_max_model_length)` |
| Precision | bf16, gradient checkpointing | `train_grpo.py` `GRPOConfig` |
| Chat template | `enable_thinking=False` | `train_grpo.py` `GRPOConfig(chat_template_kwargs)` |
| Eval sizes | 30 (trained), 30 (held-out), 250 (GSM8K-X) | `modal_train.py` `main` |
| Eval token limit | 1024 | `modal_train.py` `main(max_tokens=1024)` |
| Eval seed | 42 (eval items use seed + 10,000,000) | `modal_train.py` `main`, its docstring |
| Eval decoding | greedy, non-thinking | `modal_train.py` docstring |
