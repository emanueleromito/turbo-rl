A fake `verifiers` package for CPU tests (tests/test_verifiers_env.py). It copies the names and
signatures turbo-rl uses from verifiers 1f457da17a0408ef062f2c11576e67d2cd66126a (MIT licence,
Copyright (c) 2026 Prime Intellect) and keeps only the behaviour they need. Datasets are lists
of dicts instead of `datasets.Dataset`. `vf_fake_env.py` is a fake env package.
