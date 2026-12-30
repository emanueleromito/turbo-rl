"""Metric loggers: W&B, TensorBoard, MLflow and SwanLab mirror the step and eval records.

The files under the run dir stay the record of a run: `steps.jsonl` (one line per step) and
`eval.jsonl` (one line per eval cell) are written as they happen and can be followed with
`tail -f`. A logger only mirrors them. Each backend is optional and imported only when enabled.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import secrets
from pathlib import Path
from typing import Protocol

from turbo_rl.wandb_log import WandbLogger, scalars
from turbo_rl.wandb_log import check_available as check_wandb

MLFLOW_ID_FILE = "mlflow_id.txt"
SWANLAB_ID_FILE = "swanlab_id.txt"
LOGGED_STEPS_FILE = "logged_steps.json"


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
    if cfg.logging.swanlab and importlib.util.find_spec("swanlab") is None:
        raise ModuleNotFoundError("logging.swanlab needs the swanlab package: pip install swanlab")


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


class SwanLabLogger:
    """The run id is kept in `swanlab_id.txt`, so a resumed run continues the same SwanLab run."""

    def __init__(self, cfg, run_dir: Path) -> None:
        import swanlab

        self._swanlab = swanlab
        self._last_step = None
        id_path = Path(run_dir) / SWANLAB_ID_FILE
        if id_path.exists():
            run_id = id_path.read_text(encoding="utf-8").strip()
        else:
            run_id = secrets.token_hex(8)
            id_path.write_text(run_id, encoding="utf-8")
        log = cfg.logging
        self._run = swanlab.init(project=log.swanlab_project, workspace=log.swanlab_workspace,
                                 experiment_name=cfg.run.name, config=cfg.model_dump(),
                                 logdir=str(Path(run_dir) / "swanlab"), mode=log.swanlab_mode,
                                 id=run_id, resume="allow")

    def _log(self, values: dict, step: int) -> None:
        self._last_step = step if self._last_step is None else max(step, self._last_step)
        self._run.log(values, step=step)

    def step(self, record: dict) -> None:
        self._log(scalars(record), record["step"])

    def eval(self, step: int, means: dict[str, float]) -> None:
        self._log({f"eval/{split}": acc for split, acc in means.items()}, step)

    def finish(self, summary: dict | None = None) -> None:
        if summary:
            values = {f"summary/{k}": v for k, v in scalars(summary).items()}
            self._run.log(values, step=self._last_step)  # None: no step seen
        self._swanlab.finish()


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out |= _flat(v, f"{prefix}{k}.")
        else:
            out[f"{prefix}{k}"] = v
    return out


class MultiLogger:
    """Sends every call to each logger; one that fails to finish does not stop the others.

    A restarted or resumed run repeats the steps since its checkpoint. A `step` or `eval` call
    whose step is not above the highest one sent is skipped. With `path`, those two numbers are
    kept in that file, so they also hold for a later process."""

    def __init__(self, loggers: list, path: Path | None = None) -> None:
        self.loggers = loggers
        self.path = path
        self.sent = {"step": -1, "eval": -1}  # -1: nothing sent (an eval of step 0 exists)
        if path is not None:
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.sent = {kind: int(saved[kind]) for kind in self.sent}
            except (OSError, ValueError, TypeError, KeyError):  # missing or unreadable
                pass

    def _mark(self, kind: str, step: int) -> None:
        self.sent[kind] = step
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.sent), encoding="utf-8")
        os.replace(tmp, self.path)

    def step(self, record: dict) -> None:
        if record["step"] <= self.sent["step"]:
            return
        for log in self.loggers:
            log.step(record)
        self._mark("step", record["step"])

    def eval(self, step: int, means: dict[str, float]) -> None:
        if step <= self.sent["eval"]:
            return
        for log in self.loggers:
            log.eval(step, means)
        self._mark("eval", step)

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
             (cfg.logging.mlflow, MlflowLogger), (cfg.logging.swanlab, SwanLabLogger)]
    loggers = []
    try:
        for on, kind in kinds:
            if on:
                loggers.append(kind(cfg, run_dir))
    except BaseException:
        MultiLogger(loggers).finish()
        raise
    return MultiLogger(loggers, Path(run_dir) / LOGGED_STEPS_FILE) if loggers else None
