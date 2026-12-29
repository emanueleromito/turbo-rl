"""Metric loggers: W&B, TensorBoard and MLflow mirror the controller's step and eval records.

The files under the run dir stay the record of a run: `steps.jsonl` (one line per step) and
`eval.jsonl` (one line per eval cell) are written as they happen and can be followed with
`tail -f`. A logger only mirrors them. Each backend is optional and imported only when enabled.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from typing import Protocol

from turbo_rl.wandb_log import WandbLogger, scalars
from turbo_rl.wandb_log import check_available as check_wandb

MLFLOW_ID_FILE = "mlflow_id.txt"


class Logger(Protocol):
    """What a logging backend must have."""

    def step(self, record: dict) -> None: ...

    def eval(self, step: int, means: dict[str, float]) -> None: ...

    def finish(self, summary: dict | None = None) -> None:
        """`summary` is None when the run failed."""
        ...


def _need(module: str, extra: str, key: str) -> None:
    if importlib.util.find_spec(module) is None:
        raise ModuleNotFoundError(f"logging.{key} needs the {module} package: "
                                  f"pip install 'turbo-rl[{extra}]'")


def check_available(cfg) -> None:
    """Fail at start for an enabled backend that is not installed."""
    if cfg.logging.wandb:
        check_wandb()
    if cfg.logging.tensorboard:
        _need("tensorboard", "tensorboard", "tensorboard")
    if cfg.logging.mlflow:
        _need("mlflow", "mlflow", "mlflow")


class TensorBoardLogger:
    """Writes event files under `tensorboard/` in the run directory."""

    def __init__(self, cfg, run_dir: Path) -> None:
        from torch.utils.tensorboard import SummaryWriter

        self._writer = SummaryWriter(log_dir=str(Path(run_dir) / "tensorboard"))

    def step(self, record: dict) -> None:
        for key, value in scalars(record).items():
            self._writer.add_scalar(key, value, record["step"])

    def eval(self, step: int, means: dict[str, float]) -> None:
        for split, acc in means.items():
            self._writer.add_scalar(f"eval/{split}", acc, step)

    def finish(self, summary: dict | None = None) -> None:
        self._writer.close()


def mlflow_name(key: str) -> str:
    """MLflow allows letters, digits, '_', '-', '.', ' ', '/' in names; others become '_'."""
    return re.sub(r"[^\w\-. /]", "_", key)


class MlflowLogger:
    """The run id is kept in `mlflow_id.txt`, so a resumed run continues the same MLflow run."""

    def __init__(self, cfg, run_dir: Path) -> None:
        import mlflow

        self._mlflow = mlflow
        log = cfg.logging
        if log.mlflow_tracking_uri:
            mlflow.set_tracking_uri(log.mlflow_tracking_uri)
        mlflow.set_experiment(log.mlflow_experiment)
        id_path = Path(run_dir) / MLFLOW_ID_FILE
        if id_path.exists():
            mlflow.start_run(run_id=id_path.read_text(encoding="utf-8").strip())
        else:
            run = mlflow.start_run(run_name=cfg.run.name)
            id_path.write_text(run.info.run_id, encoding="utf-8")
            params = {mlflow_name(k): str(v)[:500] for k, v in _flat(cfg.model_dump()).items()}
            items = list(params.items())
            for i in range(0, len(items), 100):  # MLflow takes at most 100 params per call
                mlflow.log_params(dict(items[i : i + 100]))

    def _log(self, values: dict, step: int | None) -> None:
        self._mlflow.log_metrics({mlflow_name(k): float(v) for k, v in values.items()},
                                 step=step)

    def step(self, record: dict) -> None:
        self._log(scalars(record), record["step"])

    def eval(self, step: int, means: dict[str, float]) -> None:
        self._log({f"eval/{split}": acc for split, acc in means.items()}, step)

    def finish(self, summary: dict | None = None) -> None:
        if summary:
            self._log({f"summary/{k}": v for k, v in scalars(summary).items()}, None)
        self._mlflow.end_run(status="FINISHED" if summary is not None else "FAILED")


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out |= _flat(v, f"{prefix}{k}.")
        else:
            out[f"{prefix}{k}"] = v
    return out


class MultiLogger:
    """Sends every call to each logger; one that fails to finish does not stop the others."""

    def __init__(self, loggers: list) -> None:
        self.loggers = loggers

    def step(self, record: dict) -> None:
        for log in self.loggers:
            log.step(record)

    def eval(self, step: int, means: dict[str, float]) -> None:
        for log in self.loggers:
            log.eval(step, means)

    def finish(self, summary: dict | None = None) -> None:
        errors = []
        for log in self.loggers:
            try:
                log.finish(summary)
            except Exception as exc:  # finish the others, then raise
                errors.append(exc)
        if errors:
            raise errors[0]


def make_logger(cfg, run_dir: Path) -> MultiLogger | None:
    """The enabled backends as one logger, or None."""
    kinds = [(cfg.logging.wandb, WandbLogger), (cfg.logging.tensorboard, TensorBoardLogger),
             (cfg.logging.mlflow, MlflowLogger)]
    loggers = []
    try:
        for on, kind in kinds:
            if on:
                loggers.append(kind(cfg, run_dir))
    except BaseException:
        MultiLogger(loggers).finish()
        raise
    return MultiLogger(loggers) if loggers else None
