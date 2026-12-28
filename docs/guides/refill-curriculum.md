# Refill and curriculum

Groups where all answers got the same reward carry no signal and are skipped. When most groups
are like that, the tasks are too easy or too hard for the model.

```yaml
rollout: {refill: true}         # replace zero-signal groups with new prompts
tasks: {selector: adaptive}     # sample buckets with no signal less often
```

```yaml
tasks:
  source: "examples/arithmetic.py:Arithmetic"
  difficulty: 1                 # promote needs difficulty >= 1
  selector: curriculum
  curriculum: {easy: 0.9, hard: 0.0, promote: true, promote_at: 0.8}
```

The curriculum closes buckets that are almost always solved or never solved, opens them again
after `readmit_after` steps, and with `promote` moves solved tasks one level up. Evaluation stays
at `tasks.difficulty`. `tasks.matched: true` turns all selectors off; use it for runs that must
see the same problems.
