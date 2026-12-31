# Scoring and evaluation

Your class or file says whether an answer is right. This page covers what turbo-rl does around that
score, and how it measures progress on problems the model has not trained on.

## Reward guards

A model trained on rewards finds shortcuts, such as giving an answer with no working. Guards are
small rules that close the common ones. The example config uses all four:

```yaml
rewards:
  guards: [answer_tag, format_bonus, min_working, drop_truncated]
```

They are applied in this order:

- `answer_tag`: score only the text inside the last `<answer>...</answer>`. No tag, no reward.
- `format_bonus`: add `rewards.format_bonus` (0.1) when the reply has exactly one opening and one
  closing tag and is under the token limit.
- `min_working`: pay out only if at least `rewards.min_working_chars` (50) characters, spaces not
  counted, come before the first `<answer>`.
- `drop_truncated`: an answer cut off at the token limit is left out of the training loss.

To score the whole reply yourself, keep only `drop_truncated`.

## Problems it never trains on

A rising reward can mean the model learned the skill, or only the training tasks. Two settings tell
them apart:

```yaml
tasks:
  held_out_tasks: [subtract]    # evaluated, never trained on
eval:
  every_steps: 50
  at_start: true                # also evaluate the model before training
```

At each evaluation the model answers new problems from every task, held-out ones included. Add
`at_start` to `my_run.yaml`: without it you have nothing to compare the later numbers with.

To evaluate the final model again, for example after changing your scoring:

```bash
turbo-rl eval runs/my_run
```

This needs `run.save_final: true` and appends rows marked `rerun: true` to `eval.jsonl`.

## In detail

- **Seeds.** A task name, a seed, a language and a difficulty fully define a problem. Training seeds
  are below 1,000,000,000 and evaluation seeds start there. The sampler stops the run if it is ever
  asked to train on an evaluation seed or a held-out task.
- **Evaluation.** Every `eval.every_steps` steps and after the last one, with greedy decoding, up to
  `eval.max_new_tokens`. It uses `eval.seeds_per_task` problems (100) per task, at
  `tasks.difficulty`, in `eval.languages` (default `tasks.languages`), plus every JSONL file in
  `eval.benchmarks`. If `answer_tag` is a guard, the text in the tag is scored; no other guard
  applies.
- **One weight version.** Evaluation runs between steps, so all its answers come from the same
  weights. `eval.jsonl` records which (`weight_version`).
- **Reward workers.** Answers are scored in up to 4 separate processes per machine, each with your
  tasks loaded once. An answer that takes longer than `rewards.timeout_seconds` (5) or raises an
  error scores 0 and is counted. After a timeout the processes are restarted and the unfinished
  answers are scored again.

Next: [how the model learns](loss.md) from these scores. If you use the `verifiers` library, see
[Train on a verifiers env](verifiers.md) first.
