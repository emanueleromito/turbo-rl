# Contributing

## Tests on the CPU (Windows, Linux, macOS)

    make install
    PYTHONPATH=src .venv/Scripts/python.exe -m pytest tests -q -p no:cacheprovider --junitxml=_local/tests.xml

On Linux and macOS the interpreter is `.venv/bin/python`. The suite trains tiny random models with
the `hf` backend and takes several minutes. Count passed, failed and skipped tests from the junit
XML file, not from the console output.

Tests that skip themselves on a CPU machine:

- `tests/test_gpu.py`: needs a CUDA GPU and vLLM (Linux). It measures the two-adapter slowdown,
  the engine/trainer agreement of the sync, full-drain and speculative variants, and the QLoRA
  gap (also needs `bitsandbytes`). `TURBO_RL_TEST_MODEL` points it at a local model snapshot.
  `modal run --detach scripts/modal_run.py --arm gpu-test` runs it on Modal, which costs money.
- `tests/test_vllm_real.py`: needs vLLM.
- `tests/test_verifiers_real.py`: needs `verifiers` and `datasets`.

## Lint

    .venv/Scripts/python.exe -m ruff check src tests scripts

Line length 100, rules E, F and I (`pyproject.toml`). `make lint` runs the same check.

## Config changes

`docs/reference/config.md` holds tables generated from `src/turbo_rl/config.py`. After changing a key, a
default or a validator, run:

    PYTHONPATH=src .venv/Scripts/python.exe scripts/gen_config_docs.py --write

`tests/test_config_docs.py` fails when the tables are stale or a key is missing. Edit the prose
outside the generated block by hand; the script keeps it.

## Docs site

The pages live in `docs/`, the menu in `mkdocs.yml`. To see the site while you edit:

    make docs-serve        # http://127.0.0.1:8000

`make docs` builds it once and fails on a broken link. GitHub Actions publishes the site on every
push to `main` (`.github/workflows/docs.yml`).

## Numbers in docs

Every figure in a doc, a report or a PR comes from a script that someone can run again, and the
text names that script or the file it wrote. Scripts take `--seed` where they sample, and print
a SHA-256 of their output. A number nobody measured is written as "not measured". A guess is
labelled as a guess. Reports follow `experiments/README.md`: no number is typed by hand.

## Paid runs

`scripts/modal_run.py` runs on paid GPUs. Every arm has a timeout that caps its cost, but ask
before you start one. Run logs are not committed; fetch them into `_local/`.
