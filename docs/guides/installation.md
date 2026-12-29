# Installation

You need Linux and an NVIDIA GPU, on your own machine or in the cloud, and
[uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/emanueleromito/turbo-rl
cd turbo-rl
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e .
```

This also installs vLLM, which generates the answers. vLLM has no Windows or macOS version. There
turbo-rl still runs on the CPU, which is slow but enough to [try it out](first-run.md#without-a-gpu).

Extras, for example `uv pip install -e ".[wandb]"`:

| Extra | For |
|---|---|
| `wandb`, `tensorboard`, `mlflow` | [Logging](logging.md) |
| `qlora` | [QLoRA](lora.md#qlora) |

Next: [your first run](first-run.md).
