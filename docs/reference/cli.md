# Command line

`turbo-rl --help` lists the commands, and `turbo-rl <command> --help` shows the options of one.

## turbo-rl train

```bash
turbo-rl train CONFIG [--resume RUN_DIR|auto]
```

Run a training on every visible GPU.

| Argument | Meaning |
|---|---|
| `CONFIG` | The YAML file ([keys](config.md)) |
| `--resume RUN_DIR` | Go on from the newest good checkpoint in this run directory. The run's name and output directory come from it. With `cluster.checkpoint_url`, later checkpoints there are [downloaded first](../guides/resume.md#on-a-new-machine), and the directory does not have to exist |
| `--resume auto` | [Start or resume with the same command](../guides/resume.md#machines-that-can-be-taken-away): resume in `<run.output_dir>/<run.name>` if there is a checkpoint for it, there or under `cluster.checkpoint_url`, else start a new run. Write `./auto` for a directory called `auto` |

Prints the run directory when it is done.

## turbo-rl report

```bash
turbo-rl report RUN_DIR... [--target REWARD] [--html FILE] [--samples N]
```

One row per run, columns separated by tabs.

| Argument | Meaning |
|---|---|
| `RUN_DIR...` | One or more finished runs. With `--html`, also runs still going or failed |
| `--target REWARD` | Fill `time_to_target_s`: training seconds until the 20-step mean reward first reached this |
| `--html FILE` | Write one HTML file with the table and curves, and print `wrote FILE` instead of the rows |
| `--samples N` | With `--html`: show the newest N answers of each run's `samples.jsonl` (default 20, 0 = none) |

The HTML file has the same table, then a line chart over the steps for each of `reward_mean`, each
evaluation split, `zero_variance_share`, `truncated_share`, `completion_tokens_mean`, `loss`,
`grad_norm`, `agreement_gap`, `step_time_s`, `tokens_per_s` and `slot_fill`
([fields](files.md#stepsjsonl)). A metric that no run has is left out. A run without
`summary.json` shows `-` in the table. A line has at most 500 points: of a longer run, every k-th
step and the last are drawn. Empty, NaN and infinite values leave a gap. Rows that `turbo-rl eval`
added to `eval.jsonl` are not drawn. Runs in directories of the same name are told apart by `(2)`,
`(3)` and so on.

Last comes one "Sampled answers" section per run that has
[`samples.jsonl`](files.md#samplesjsonl), newest step first. Each answer is closed until clicked. Its
summary line has the step, training or evaluation, task, language, reward, token count and finish
reason, as far as the line has them. An answer that ended by `length` or `cancelled` is marked as cut
off. With `token_texts` and `logprobs`, the answer is shown token by token, in five background
strengths by probability (bounds 0.9, 0.5, 0.2 and 0.05), with the probability on hover; otherwise
as plain text. A character split over several tokens is a replacement character in `token_texts`; for
such an answer the page shows `text` as plain text first and the tokens below it. At most 4000 tokens
or 20000 characters are shown of each, and a note says how many were left out.

Columns: `run`, `steps`, `wall_clock_s`, `gpu_hours`, `step_time_mean_s`, `generate`, `train`,
`sync`, `idle`, `slot_fill_mean`, `bubble_ratio_mean`, `tokens_per_s`, `reward_mean_last20`,
`agreement_check_gap`, `time_to_target_s`, then one `eval:<split>` column per evaluation split, from
the last evaluation. They are explained under [Run files](files.md#summaryjson).

## turbo-rl dashboard

```bash
turbo-rl dashboard RUNS_DIR [--port N]
```

Serve a read-only web page of the runs directly under `RUNS_DIR`, on 127.0.0.1 only, until Ctrl+C
([guide](../guides/logging.md#watch-runs-in-a-browser)). `--port` defaults to 0, any free port.
It prints the address with a token made at this start (`TURBO_RL_TOKEN` is not used). Only GET is
served, and a request without the token or its cookie gets 401.

## turbo-rl eval

```bash
turbo-rl eval RUN_DIR
```

Evaluate `final/` again with the run's own config. Prints the accuracy per split and appends rows
marked `rerun: true` to `eval.jsonl`. The run must have been made with `run.save_final: true`.
If there is no `final/`, it says so and exits with code 1.
For a QLoRA run it loads the base model and puts `final/adapter/` on it.

## turbo-rl ctl

```bash
turbo-rl ctl RUN_DIR COMMAND [KEY=VALUE...]
```

Send a command to a running training. It needs `control.enabled: true` in the run's config and the
same `TURBO_RL_TOKEN` in this shell.

| Command | Effect |
|---|---|
| `status` | Print the step and what is pending |
| `pause` | Hold the run after the current step |
| `resume` | Let it go on |
| `checkpoint` | Write a checkpoint after the current step |
| `stop` | Write a checkpoint after the current step, then end the run without `final/` |
| `set KEY=VALUE...` | Change [these keys](config.md#keys-the-control-api-can-change) from the next step on |

Prints the reply as JSON. The same commands are available over [HTTP](http.md).

## turbo-rl profile

```bash
turbo-rl profile [--name NAME] [--output-dir DIR] -- COMMAND...
```

Run any command and sample the GPUs while it runs.

| Argument | Meaning |
|---|---|
| `--name NAME` | Name of the run directory. Default: `profile_` and the time |
| `--output-dir DIR` | Parent directory. Default: `runs` |
| `COMMAND...` | The command to measure, after `--` |

Writes `gpu.jsonl` and `summary.json`, and exits with the command's own exit code.

## turbo-rl worker

```bash
turbo-rl worker --controller HOST:PORT --gpu INDEX|all [--wait SECONDS]
```

Run the workers of a run on several GPUs. The launchers `local`, `ssh`, `slurm` and `ray` call this for you;
with `external` you [start it yourself](../guides/multi-machine.md#anything-else), and with `skypilot`
the [SkyPilot task](../guides/multi-machine.md#skypilot) does. The token is read from
`TURBO_RL_TOKEN`.

| Argument | Meaning |
|---|---|
| `--controller HOST:PORT` | Address of the controller |
| `--gpu INDEX` | Run one worker on this GPU, counted among the visible ones |
| `--gpu all` | Start one worker process per visible GPU (at least one) and wait for them |
| `--wait SECONDS` | How long to wait for the controller's first message. Default: 30. After it, a worker exits when the controller is silent for 30 s |

With `--gpu all` the exit code is 0 when all workers ended with 0. When one fails, the others are
stopped and the command exits with its code.

## Environment variables

| Variable | Meaning |
|---|---|
| `CUDA_VISIBLE_DEVICES` | The GPUs a run may use |
| `TURBO_RL_HEARTBEAT_URL` | An `http://` or `https://` address to request while a run makes progress ([details](../guides/logging.md#be-told-when-a-run-stops)). Unset: no request |
| `TURBO_RL_TOKEN` | Secret for the control API and for `cluster.launcher: external` or `skypilot`. Set the same value on every side |
| `TURBO_RL_VLLM_ANY_VERSION` | `1`: start on a vLLM version other than the pinned one. The internal paths are still checked |
