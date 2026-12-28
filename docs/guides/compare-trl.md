# Compare with TRL

`turbo-rl profile` wraps any command with the same NVML sampler and wall clock that turbo-rl uses:

```bash
turbo-rl profile --name trl_run -- python scripts/train_trl.py configs/my_run.yaml \
    --model /path/to/model/snapshot --out runs/trl_run/train
```

It writes `gpu.jsonl` and `summary.json` under `runs/<name>/`. `scripts/train_trl.py` runs TRL's
GRPO with the model, answer length, thinking mode and LoRA settings of a turbo-rl config.
`--baseline` picks the TRL setting:

- `colocate` (default);
- `sleep`: adds vLLM sleep mode;
- `dapo`: rows with zero advantage are not forwarded;
- `async`: `AsyncGRPOTrainer`, against a vLLM server started with `--serve` on another GPU
  (`--server-url`).

The script's docstring lists how each differs from turbo-rl. Then compare:

```bash
python scripts/compare_efficiency.py runs/turbo_run runs/trl_run \
    --usd-per-gpu-hour 3.20 --trl-config configs/my_run.yaml
```

The price is required; 3.20 is only an example. The script prints a table, a JSON line and its
SHA-256. On Modal the TRL arms are `big-trl`, `big-trl-sleep`, `big-trl-dapo` and
`big-trl-async --gpus 2`. Only `big-trl` (colocate) has been run so far.
