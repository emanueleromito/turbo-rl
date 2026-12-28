# Checkpoints and restarts

Every `cluster.checkpoint_every_steps` steps (50) the controller writes
`checkpoints/step_XXXXXXXX.pt`. It is a dict of named states: `trainer` (weights, optimizer, lr
schedule), `sampler` (position), `selector`, `scheduler` (long queue and open prompts), `rng`, the
step, the counters and the elapsed time. A loader skips names it does not know. The file is written
to a temporary name, fsynced and renamed, so a crash leaves the previous file whole.
`load_checkpoint` skips a file that does not load and takes the one before.
`cluster.keep_checkpoints` (1) sets how many are kept; `cluster.async_checkpoint` writes from a CPU
copy in a background thread.

`turbo-rl train <config> --resume <run_dir>` takes the run name and output dir from `<run_dir>`,
loads the newest good checkpoint, cuts `steps.jsonl` and `eval.jsonl` back to its step and goes on.
A strict run resumes exactly. A carry-over run does not: answers waiting in the buffer are not in
the checkpoint, and their prompts are generated again.

A lost worker (`WorkerLost`) stops the run. With `cluster.max_restarts` above 0, `train()` starts
all workers again and resumes from the last checkpoint, up to that many times. Each restart is
added to `restarts` in `summary.json` as `{"after_step", "error"}`. With no checkpoint yet, the run
starts again from step 0 with new log files.

The final model goes to `final/` (LoRA merged) when `run.save_final` is true and the run was not
stopped by `turbo-rl ctl ... stop`.
