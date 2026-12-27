# Tutorial

This walks through a first training run, from installing the package to reading the results, and
then shows how to bring your own tasks and how to use more than one GPU. Every config key used
here is defined, with its default, in `src/turbo_rl/config.py`.

## Install and check

    make install
    make test

`make install` makes a Python 3.12 virtual environment in `.venv` and installs the package with
its dev tools. The default task source is a multilingual fork of Reasoning Gym, which is installed
from a checkout next to this one:

    uv pip install -e ../rlvr-taskgen

vLLM, the fast generation engine, is only installed on Linux. On other systems you can still run
the tests, because they train a tiny random model on the CPU with the slower Hugging Face backend
(`rollout.backend: hf`). `tests/test_controller.py` is the end-to-end run, and its `_config`
function is a working example of the smallest possible config.

## A first run

Start from `configs/pilot_strict.yaml`. It trains Qwen3-0.6B-Base on ten Reasoning Gym tasks in
every language the task source has, and keeps ten other tasks aside for evaluation. Copy it, give
the run a name and lower `run.steps` while you try things out:

    cp configs/pilot_strict.yaml configs/my_run.yaml
    turbo-rl train configs/my_run.yaml

The command uses every GPU it can see. The run writes everything into `runs/<run.name>/`:

| File | What it holds |
|---|---|
| `config.yaml` | The full config after defaults were filled in |
| `steps.jsonl` | One record per step: reward, step time, GPU time split, slot fill, staleness |
| `eval.jsonl` | Accuracy per task and language at each evaluation |
| `gpu.jsonl` | NVML samples |
| `events.jsonl` | When each GPU started and stopped generating, training and syncing |
| `summary.json` | Totals for the run, package versions and the agreement check result |
| `checkpoints/` | Training state every `cluster.checkpoint_every_steps` steps |
| `control.jsonl` | Commands from `turbo-rl ctl`, with `control.enabled` |
| `final/` | The trained model and tokenizer, unless `run.save_final` is false |

Before the first update the run checks that the engine and the trainer agree on the
log-probabilities of a few sampled answers. If they don't, it stops with an error that gives the
gap. In that case try `model.dtype: fp16` first. Raising `check.agreement_max_gap` also works,
but then you are training with a known mismatch, so do it on purpose. `loss.mismatch: correct`
goes on instead and corrects the loss with importance weights; `warn` only goes on.

The `loss:` section holds the loss variants (see `docs/ARCHITECTURE.md`). The defaults are the
plain GRPO loss. Some recipes:

    loss:                      # Dr.GRPO
      scale_rewards: none
      aggregation: fixed

    loss:                      # DAPO: Clip-Higher and overlong shaping
      clip_high: 0.28
      overlong_buffer: 256     # must be below rollout.max_new_tokens

    loss:                      # IcePop
      mismatch: correct
      correction: {level: token, mode: mask, floor: 0.5, cap: 5.0}

Whether any of them helps on your tasks has to be measured.

## Reading the results

`turbo-rl report` prints one row per run as a tab-separated table: step time, GPU-hours, the share
of GPU time spent generating, training, syncing and idle, how full the engines were, tokens per
second, the mean reward over the last 20 steps and the last evaluation:

    turbo-rl report runs/my_run runs/other_run
    turbo-rl report runs/my_run --target 0.6

With `--target`, the table also gives the seconds until the 20-step mean reward first reached
that value, which is a better way to compare two configs on speed than step time alone. `turbo-rl eval runs/my_run`
runs the evaluation again on the saved model and appends the rows to `eval.jsonl`.

## Choosing a mode

`mode: strict` is fully on-policy. Each step asks for a few more answer groups than it needs
(`rollout.over_request`, 1.25 by default), closes once enough have finished and throws the rest
away. `mode: carryover` keeps the unfinished answers and lets them finish in the next step, so less
generation is wasted, at the price of training on answers that are up to `train.max_version_lag`
weight versions old. Each answer is still generated with a single set of weights. Start with
strict, and switch to carry-over when the step time is dominated by a few long answers. With LoRA
the old and new adapters are served side by side; `train.carryover_drain: true` serves one version
at a time instead, which full fine-tuning needs.

Groups where every answer got the same reward carry no learning signal and are skipped
(`train.train_zero_advantage: true` trains on them anyway, which only costs time). If most
groups end up like that, the tasks are too easy or too hard for the model. `tasks.selector:
adaptive` samples less often from the tasks, difficulties and languages whose groups keep coming
back with no signal, while still visiting each of them now and then. `rollout.refill: true` replaces dropped groups
with new ones so the step keeps its full batch, and `tasks.selector: curriculum` pauses buckets
that are solved almost always or never and can move tasks to a harder difficulty
(`tasks.curriculum.promote`).

## Your own tasks

Set `tasks.source: jsonl` and point `tasks.path` at a file with one problem per line:

    {"task": "add", "seed": 0, "language": "en", "prompt": "What is 2 + 3?", "answer": "5"}

`difficulty` and `system` are optional. The file must hold every task, seed and language the
sampler will ask for, which means `tasks.items_per_task` seeds per task and language for training
plus the evaluation seeds for the held-out tasks. An answer scores 1.0 when the text inside the
model's last `<answer>...</answer>` tag equals the gold answer after trimming spaces, and 0.0
otherwise, so the prompt or the system message has to ask for that tag. The reward guards in
`rewards.guards` add a small bonus for a well-formed reply and give nothing to replies with no
working before the answer; `src/turbo_rl/rewards/guards.py` explains each one.

## Train on a verifiers env

turbo-rl can train on a single-turn [verifiers](https://github.com/PrimeIntellect-ai/verifiers)
environment, the kind `prime-rl` uses. Install verifiers and the env package in your own venv
(they are not turbo-rl dependencies); the code is written against verifiers commit `1f457da1`.

    tasks:
      source: verifiers
      languages: [en]            # must include tasks.verifiers.language
      verifiers:
        env: dolci-ifeval-env    # the name load_environment takes
        args: {num_eval_examples: 200}
        language: en
    rewards:
      guards: [drop_truncated]

The prompt and system prompt come from the env, and its rubric scores the whole reply, so the
`answer_tag`, `format_bonus` and `min_working` guards are refused. Evaluation uses the env's eval
dataset; if it has none, set `holdout` to keep the last rows of the training set for evaluation.
Envs whose eval set comes from the training split (like `dolci-ifeval-env`) need
`num_eval_examples`, otherwise every training row would be dropped as an eval row.

Multi-turn and tool envs are refused with an error. Envs with an LLM judge are refused too,
unless `tasks.verifiers.allow_judge: true`. Before turning it on, know that every answer then
costs one paid API call (and may need a larger `rewards.timeout_seconds`), and that the judge's
outputs become training signal: check the judge model's licence and terms, and record which model
judged.

`tests/test_verifiers_env.py` runs against a fake verifiers module. `tests/test_verifiers_real.py`
runs against the real one and is skipped when verifiers is not installed.

## Resuming

A stopped run can go on from its last checkpoint:

    turbo-rl train configs/my_run.yaml --resume runs/my_run

The steps after the checkpoint are run again and their old records are dropped, so the logs read
as if the run had never stopped. Problems, queues and random state are restored, so a resumed run
trains on the same problems as one that never stopped.

On several GPUs, `cluster.max_restarts: 2` lets the run start new workers and resume on its own
when one is lost. Keep more than one checkpoint (`cluster.keep_checkpoints: 2`) if the disk is
not reliable: a damaged newest file is skipped.

## Controlling a running run

Set a token and turn the API on:

    export TURBO_RL_TOKEN=$(python -c "import secrets; print(secrets.token_hex(16))")
    # in the config: control: {enabled: true}

Then, from another shell with the same token:

    turbo-rl ctl runs/my_run status
    turbo-rl ctl runs/my_run pause
    turbo-rl ctl runs/my_run resume
    turbo-rl ctl runs/my_run set train.learning_rate=5e-6 eval.every_steps=25
    turbo-rl ctl runs/my_run checkpoint
    turbo-rl ctl runs/my_run stop

`stop` writes a checkpoint after the current step and ends the run without saving `final/`;
`--resume` goes on from there. A changed learning rate is kept in the checkpoint; the other
changed keys are not, so give them in the config when you resume.

## Less GPU memory: QLoRA

With LoRA on, the base model can be loaded in 4 bits (needs `bitsandbytes`, a CUDA GPU and the
vLLM engine):

    model:
      quantize: nf4
      lora:
        enabled: true

The engine serves the same 4-bit base. `model.engine_quantized: false` serves the bf16 base
instead, which uses more memory and widens the engine/trainer gap (see `docs/LIMITS.md`).

## More GPUs and machines

On one machine nothing changes: with more than one visible GPU the run starts one worker per GPU,
and each worker both generates and trains. `rollout.prompts_per_step` is the global batch, split
across the workers, so the same config trains on the same amount of data on any number of GPUs.

For several machines over SSH, list them in a file, one per line, with the machine you launch
from among them:

    cluster:
      launcher: ssh
      hosts_file: hosts.txt
      controller_port: 5555

Each host needs passwordless SSH, the repository installed at the same path with the same Python,
and a route back to the launching machine on `controller_port`. Under Slurm, set
`cluster.launcher: slurm` and run `turbo-rl train` inside the allocation, from a batch script; it
starts the workers itself with `srun`, one per GPU on every node.

When another tool starts the machines (Modal, Kubernetes), set `cluster.launcher: external` and
`cluster.workers` to the total number of GPUs, put the same secret in `TURBO_RL_TOKEN` on every
machine, run `turbo-rl train` on one of them and `turbo-rl worker --controller <host>:<port> --gpu
<i>` once per GPU everywhere. `scripts/modal_run.py --arm two-machines` does this on Modal.

## Profiling other trainers

`turbo-rl profile` measures any command with the same NVML sampler, which is how turbo-rl was
compared with other trainers:

    turbo-rl profile --name trl_run -- python scripts/train_trl.py configs/my_run.yaml \
        --model /path/to/model/snapshot --out runs/trl_run/train

It writes `gpu.jsonl` and `summary.json` under `runs/<name>/`. `scripts/train_trl.py` runs TRL's
GRPO with the model, answer length, thinking mode and LoRA settings of a turbo-rl config, and
`scripts/compare_efficiency.py` puts the profiled run and turbo-rl runs side by side in one table.

`--baseline` picks the TRL setting: `colocate` (the default), `sleep` (adds
`vllm_enable_sleep_mode`), `dapo` (rows with zero advantage are not forwarded, as turbo-rl skips
them) or `async` (TRL's `AsyncGRPOTrainer` against a vLLM server started with `--serve` on another
GPU). The script's docstring lists how each one differs from turbo-rl. On Modal the arms are
`big-trl`, `big-trl-sleep`, `big-trl-dapo` and `big-trl-async --gpus 2`.
