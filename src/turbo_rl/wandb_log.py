"""W&B logging: the controller's step and eval records, as written to steps.jsonl and eval.jsonl.

The files under the run dir stay the record of a run; W&B only mirrors them. The run id is kept
in `wandb_id.txt`, so a resumed run continues the same W&B run.
"""

from __future__ import annotations

import importlib.util
import secrets
from pathlib import Path

ID_FILE = "wandb_id.txt"


def check_available() -> None:
    """Raise if W&B is not installed."""
    if importlib.util.find_spec("wandb") is None:
        raise ModuleNotFoundError("logging.wandb needs the wandb package: "
                                  "pip install 'turbo-rl[wandb]'")


def scalars(record: dict, prefix: str = "") -> dict[str, float]:
    """Numeric fields of a record, nested dicts flattened with '/'; lists and text are left out."""
    out = {}
    for key, value in record.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out |= scalars(value, f"{name}/")
        elif isinstance(value, bool):
            out[name] = int(value)
        elif isinstance(value, (int, float)):
            out[name] = value
    return out


class WandbLogger:
    """Mirrors the records to a Weights & Biases run."""

    def __init__(self, cfg, run_dir: Path) -> None:
        import wandb

        id_path = Path(run_dir) / ID_FILE
        if id_path.exists():
            run_id = id_path.read_text(encoding="utf-8").strip()
        else:
            run_id = secrets.token_hex(8)
            id_path.write_text(run_id, encoding="utf-8")
        log = cfg.logging
        self._run = wandb.init(project=log.wandb_project, entity=log.wandb_entity,
                               mode=log.wandb_mode, name=cfg.run.name, id=run_id,
                               resume="allow", dir=str(run_dir), config=cfg.model_dump())

    def step(self, record: dict) -> None:
        self._run.log(scalars(record), step=record["step"])

    def eval(self, step: int, means: dict[str, float]) -> None:
        self._run.log({f"eval/{split}": acc for split, acc in means.items()}, step=step)

    def finish(self, summary: dict | None = None) -> None:
        if summary:
            for key, value in scalars(summary).items():
                self._run.summary[key] = value
        self._run.finish()
