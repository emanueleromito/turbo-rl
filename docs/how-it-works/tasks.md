# Tasks, rewards and evaluation

## Task sources

A task name, a seed, a language and a difficulty fully define a problem. Training seeds are
0..999,999,999; evaluation seeds start at 1,000,000,000. The sampler raises on an evaluation seed,
and on a task in `tasks.held_out_tasks` (never trained, in any language).

| `tasks.source` | Problems | Score |
|---|---|---|
| `rlvr_taskgen` (default) | The rlvr-taskgen package (a multilingual Reasoning Gym fork) | The task's own checker |
| `jsonl` | A fixed file, format in `tasks/jsonl.py` | 1.0 if equal to the gold answer after stripping spaces at both ends |
| `verifiers` | One single-turn [verifiers](https://github.com/PrimeIntellect-ai/verifiers) env | The env's rubric |

- **rlvr_taskgen.** `tasks.difficulty` (one value, or one per task): 0 is the task's default
  config, k is curriculum level k-1. `tasks.min_level` is the lowest template review level used.
  `scripts/check_difficulty.py` lists levels that fail to build.
- **jsonl.** Keys `task`, `seed`, `language`, `prompt`, `answer`; optional `difficulty` (0) and
  `system`. A duplicate (task, seed, language, difficulty) raises. The file must hold every
  training problem the sampler asks for and the eval seeds of every train and held-out task.
- **verifiers.** Written against verifiers commit `1f457da17a0408ef062f2c11576e67d2cd66126a`
  (v0.2.1 plus 6 commits, reports `0.2.2.dev6`), the one the OpenEuroLLM `prime-rl` fork pins.
  verifiers is MIT; each env has its own licence. It is an optional import, not a dependency.
  Training seed `s` is row `s mod n` of the env's dataset; eval seed `1e9 + k` is row `k` of its
  eval dataset, or of the last `tasks.verifiers.holdout` training rows when it has none. Training
  rows whose prompt is in the eval set are dropped. The reply is scored by the env's rubric as one
  assistant message (async reward functions work). Refused: multi-turn, tool and image envs,
  group-scored rubrics (`NotImplementedError`), a language other than `tasks.verifiers.language`,
  `tasks.difficulty` other than 0, and LLM-judge rubrics unless `tasks.verifiers.allow_judge`.
  `is_truncated` is always passed as False.

### Rewards

The reward pool is a process pool of `min(4, cpu_count)` workers on each machine. Each answer has a
timeout of `rewards.timeout_seconds` (5); a timeout or a checker error scores 0 and is counted.
Each worker starts and builds its source once (`warm()`, if it has one) before any answer is timed.

`rewards.guards` are applied in order (`rewards/guards.py`):

- `answer_tag`: score the text inside the last `<answer>...</answer>` tag (0 without a tag).
- `format_bonus`: add `rewards.format_bonus` (0.1) when the reply has exactly one opening and one
  closing tag and is under the token limit.
- `min_working`: pay out only if at least `rewards.min_working_chars` (50) non-space characters
  come before the first `<answer>`.
- `drop_truncated`: an answer that hit the token limit is left out of the loss.

The defaults reproduce the rlvr-taskgen multilingual pilot. The verifiers source refuses the first
three (the rubric scores the whole reply).

### Evaluation

Every `eval.every_steps` steps (50) and after the last step, the model is evaluated with greedy
decoding (`eval.max_new_tokens`, default `rollout.max_new_tokens`) on:

- `eval.seeds_per_task` eval seeds (100) of every training and held-out task, at
  `tasks.difficulty`, in `eval.languages` (default `tasks.languages`);
- each JSONL file in `eval.benchmarks` (eval only).

The score is that of the `<answer>` tag text when `answer_tag` is a guard, else of the whole
stripped reply; no other guard applies. Evaluation runs between steps, so one evaluation uses one
weight version; `eval.jsonl` records it as `weight_version` (the engine's version, which can be
behind the trainer's in carry-over mode). `eval.at_start` also evaluates the base model as step 0,
except on a resume. `turbo-rl eval <run_dir>` evaluates `final/` again (LoRA is merged into it) and
appends rows marked `rerun`.
