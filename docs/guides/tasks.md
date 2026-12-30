# Your own tasks

So far the run used the example's arithmetic problems. To train on something you care about, turbo-rl
needs two things from you: prompts, and a way to score an answer. There are three ways to give them.

To follow along, copy the example and point `my_run.yaml` at the copy:

```bash
cp examples/arithmetic.py my_tasks.py
```

```yaml
tasks:
  source: "my_tasks.py:Arithmetic"
```

Then change `build` and `score` bit by bit.

## A Python class

Use this when you want your own reward, or problems made on the fly.

```yaml
tasks:
  source: "my_tasks.py:MyTasks"   # or "my_package.tasks:MyTasks"
  args: {digits: 3}               # optional, passed to the class
```

The path is relative to where you run `turbo-rl`. The class needs three methods:

```python
from turbo_rl.tasks.base import Problem

class MyTasks:
    def tasks(self) -> list[str]:
        return ["add"]

    def build(self, task, seed, language, difficulty) -> Problem:
        return Problem(task, seed, language, difficulty, f"What is {seed} + 1?",
                       "Give the result in <answer></answer>.")   # system message, or None

    def score(self, problem, answer) -> float:
        return float(answer.strip() == str(problem.seed + 1))
```

- The fields of a `Problem` are plain text (`task`, `language`, `prompt`, `system`; `system` may
  be None) and whole numbers (`seed`, `difficulty`). NumPy strings and integers are turned into
  `str` and `int`; any other type raises `TypeError`.
- `build` must return the same problem for the same arguments. Training seeds start at the run
  seed; evaluation seeds start at 1,000,000,000, so the two never mix.
- `score` gets the text inside the last `<answer>` tag, and runs in a separate process with a time
  limit (`rewards.timeout_seconds`). To get the whole reply instead, remove `answer_tag`,
  `format_bonus` and `min_working` from `rewards.guards`.
- `difficulty` is `tasks.difficulty` (0 by default). Ignore it if you have only one level.
- Optional: `languages(task)` returns the languages a task has (`["en"]` if missing), and `warm()`
  loads anything slow once per scoring process.
- An answer whose `score` raises gets 0 and counts in `reward_errors`. The first traceback from
  `score`, and from `warm()`, is shown as a warning.

## A JSONL file

Use this when you have fixed questions with one right answer each.

```yaml
tasks: {source: jsonl, path: my_tasks.jsonl, items_per_task: 1000, problem_seed: 0}
```

```json
{"task": "add", "seed": 0, "language": "en", "prompt": "What is 2 + 3?", "answer": "5", "system": "Give the result in <answer></answer>."}
```

An answer scores 1 if it equals `answer`, ignoring spaces at both ends, and 0 otherwise. `system`
and `difficulty` are optional.

The same task, seed, language and difficulty twice is an error. The file must hold every row the
run asks for:

- **Training rows.** Pass `e` over the data uses seeds `problem_seed + e * items_per_task` to
  `problem_seed + (e + 1) * items_per_task - 1`, so a second pass needs new seeds. A missing row
  stops the run.
- **Evaluation rows.** Seeds `1000000000 + k`, for `k` below `eval.seeds_per_task`, for every
  task, held-out ones included.
- **Languages.** Every seed in every language of `tasks.languages`.

## A verifiers env

[Train on a verifiers env](verifiers.md) covers environments from the `verifiers` library.

Next: [scoring and evaluation](scoring.md).
