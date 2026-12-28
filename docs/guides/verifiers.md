# Train on a verifiers env

The source is a single-turn [verifiers](https://github.com/PrimeIntellect-ai/verifiers) env, the
kind `prime-rl` uses. Install verifiers and the env package yourself; they are not turbo-rl
dependencies. The code is written against verifiers commit `1f457da1`.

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
- Evaluation uses the env's eval dataset. If it has none, `holdout` keeps the last training rows
  for evaluation.
- Envs whose eval set comes from the training split (such as `dolci-ifeval-env`) need
  `num_eval_examples`. Otherwise every training row is dropped as an eval row.
- Multi-turn, tool and image envs are refused.
- Envs with an LLM judge are refused unless `tasks.verifiers.allow_judge: true`. Every answer
  then costs one paid API call (and may need a larger `rewards.timeout_seconds`), and the judge's
  output becomes training signal. Check the judge model's licence and terms, and record which
  model judged.

`tests/test_verifiers_env.py` uses a fake verifiers module. `tests/test_verifiers_real.py` uses
the real one and is skipped when it is not installed.
