# Run on a GPU

`scripts/modal_run.py` runs fixed arms on Modal. **Every call costs money.** Each arm has a
timeout that caps the cost (`TIMEOUTS` in the script). Use `--detach`, so the run goes on if your
local process dies:

```bash
modal run --detach scripts/modal_run.py --arm B --seed 1       # strict, Qwen3-0.6B, 1 L4
modal run --detach scripts/modal_run.py --arm C --seed 1       # carry-over
modal run --detach scripts/modal_run.py --arm B --steps 50     # speed only, no evals
modal volume get turbo-rl-runs /runs/armB-s1 _local/modal_runs
```

The Qwen3-4B arms need the model on the volume first (`--arm big-download`, CPU only). They are
capped at 15 steps and 2 GPUs. The script's docstring lists every arm.

On your own Linux GPU machine, start from `configs/pilot_strict.yaml`, copy it, lower
`run.steps`, and run `turbo-rl train`. The run uses every GPU it can see.
