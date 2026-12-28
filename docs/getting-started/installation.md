# Installation

```bash
make install                       # Python 3.12 venv in .venv, package with dev tools
uv pip install -e ../rlvr-taskgen  # the default task source, from a checkout next to this one
```

vLLM, the fast engine, installs on Linux only. Without it, use `rollout.backend: hf` (plain
transformers). It is slow, but it runs on the CPU. Optional extras: `.[wandb]`,
`.[tensorboard]`, `.[mlflow]`, `.[report]`, `.[trl]`.
