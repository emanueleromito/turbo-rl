# Train on a verifiers env

If you already have an environment written for the
[verifiers](https://github.com/PrimeIntellect-ai/verifiers) library, you can train on it directly.
Otherwise skip this page.

The env must be single-turn, the kind `prime-rl` uses. Install verifiers and the env package
yourself; they are not turbo-rl dependencies. The code is written against verifiers commit `1f457da1`.

```yaml
tasks:
  source: verifiers
  languages: [en]            # must hold tasks.verifiers.language
  verifiers:
    env: dolci-ifeval-env    # the name load_environment takes
    args: {num_eval_examples: 200}
    language: en
rewards:
  guards: [drop_truncated]
```

- The prompt and system prompt come from the env. Its rubric scores the whole reply, so the
  `answer_tag`, `format_bonus` and `min_working` guards are refused.
- A reply that hit the token limit has `state["is_truncated"]` true, in training and evaluation.
  The env's rubric decides what it is worth; turbo-rl does not change the score.
- Evaluation uses the env's eval dataset. If it has none, `holdout` keeps the last training rows
  for evaluation.
- Envs whose eval set comes from the training split (such as `dolci-ifeval-env`) need
  `num_eval_examples`. Otherwise every training row is dropped as an eval row.
- Training seed `s` is row `s mod n` of the env's dataset. Training rows whose prompt is also in the
  eval set are dropped.
- Refused: multi-turn, tool and image envs, rubrics that score a whole group, and
  `tasks.difficulty` other than 0.
- Envs with an LLM judge are refused unless `tasks.verifiers.allow_judge: true`. Every answer
  then costs one paid API call (and may need a larger `rewards.timeout_seconds`; after a timeout,
  unfinished answers are scored again, which can repeat their calls), and the judge's
  output becomes training signal. Check the judge model's licence and terms, and record which
  model judged.

verifiers is MIT; each env has its own licence.

`tests/test_verifiers_env.py` uses a fake verifiers module. `tests/test_verifiers_real.py` uses
the real one and is skipped when it is not installed.

Next: [how the model learns](loss.md).
