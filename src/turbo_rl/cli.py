from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import typer

from turbo_rl.config import load_config
from turbo_rl.profiler.nvml import NvmlSampler
from turbo_rl.profiler.summary import profile_summary, write_json

app = typer.Typer(add_completion=False, help="Train language models with GRPO.")


@app.command()
def train(
    config: Path,
    # a str: as a Path, ./auto would read as auto
    resume: str = typer.Option(None, help="A run directory to go on from, or auto."),
) -> None:
    """Run training on all visible GPUs."""
    from turbo_rl.controller import train as run_train

    try:
        run_dir = run_train(load_config(config), resume)
    except NotImplementedError as e:
        typer.echo(f"turbo-rl train: {e}", err=True)
        raise typer.Exit(2) from None
    typer.echo(f"wrote {run_dir}", err=True)


@app.command("eval")
def eval_(run_dir: Path) -> None:
    """Re-run evaluation for a saved run."""
    import asyncio

    from turbo_rl.controller import load_tokenizer, make_engine, make_source, train_tasks
    from turbo_rl.eval import eval_sets, evaluate, split_means
    from turbo_rl.rewards.pool import RewardPool

    cfg = load_config(run_dir / "config.yaml")
    if not (run_dir / "final").is_dir():
        typer.echo(f"turbo-rl eval: no directory {run_dir / 'final'}: run.save_final was false, "
                   "or the run was stopped or did not finish (resume it with "
                   "`turbo-rl train --resume`)", err=True)
        raise typer.Exit(1)
    adapter = None
    if cfg.model.quantize == "none":
        cfg.model.name, cfg.model.revision = str(run_dir / "final"), None
    else:  # QLoRA: final/ holds the adapter only; serve it on the base, as in training
        from safetensors.torch import load_file

        adapter = load_file(run_dir / "final" / "adapter" / "adapter_model.safetensors")
    source = make_source(cfg)
    sets = eval_sets(cfg, source, train_tasks(cfg, source))
    engine = make_engine(cfg, load_tokenizer(cfg))
    if adapter is not None:
        engine.load_weights(1, adapter.items())  # version 0 is the base alone
    pool = RewardPool(source, cfg.rewards.timeout_seconds, "answer_tag" in cfg.rewards.guards)
    try:
        rows = asyncio.run(evaluate(cfg, engine, pool, sets, cfg.run.steps))
    finally:
        pool.close()
    with open(run_dir / "eval.jsonl", "a", encoding="utf-8") as f:
        f.writelines(json.dumps({**r, "rerun": True}) + "\n" for r in rows)
    for split, acc in split_means(rows).items():
        typer.echo(f"{split}: {acc:.4f}")


@app.command()
def worker(
    controller: str = typer.Option(..., help="Controller address, <host:port>."),
    gpu: int = typer.Option(..., help="Index of the GPU this worker uses."),
) -> None:
    """Run one worker of a multi-GPU run. The run's token is read from TURBO_RL_TOKEN."""
    from turbo_rl.cluster.worker import run_worker

    run_worker(controller, gpu)


@app.command()
def ctl(
    run_dir: Path,
    command: str = typer.Argument(..., help="status, pause, resume, checkpoint, stop or set."),
    args: list[str] = typer.Argument(None, help="For set: key=value pairs."),
) -> None:
    """Send a command to a running training (needs control.enabled and TURBO_RL_TOKEN)."""
    from turbo_rl.control import request

    def value(text: str):
        try:  # JSON numbers, true/false; YAML would read 2e-4 as a string
            return json.loads(text)
        except json.JSONDecodeError:
            return text

    body = None
    if command == "set":
        if not args or any("=" not in a for a in args):
            typer.echo("turbo-rl ctl: set needs key=value pairs", err=True)
            raise typer.Exit(2)
        body = {k: value(v) for k, v in (a.split("=", 1) for a in args)}
    elif args:
        typer.echo(f"turbo-rl ctl: {command} takes no arguments", err=True)
        raise typer.Exit(2)
    try:
        status, reply = request(run_dir, command, body)
    except (FileNotFoundError, ValueError, OSError) as e:
        typer.echo(f"turbo-rl ctl: {e}", err=True)
        raise typer.Exit(1) from None
    typer.echo(json.dumps(reply))
    if status != 200:
        raise typer.Exit(1)


def _time_to_target(run_dir: Path, target: float) -> float | None:
    """Seconds until the 20-step mean training reward first reaches `target`."""
    lines = (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()
    steps = [json.loads(line) for line in lines if line.strip()]
    elapsed = 0.0
    for i, s in enumerate(steps):
        elapsed += s["step_time_s"]
        window = [x["reward_mean"] for x in steps[max(0, i - 19) : i + 1]]
        if i >= 19 and sum(window) / len(window) >= target:
            return elapsed
    return None


def _fmt(v) -> str:
    return "-" if v is None else f"{v:.4g}" if isinstance(v, float) else str(v)


@app.command()
def report(
    run_dirs: list[Path],
    target: float = typer.Option(None, help="Reward for the time-to-target column."),
) -> None:
    """Print the summary table for one or more runs."""
    cols = ["steps", "wall_clock_s", "gpu_hours", "step_time_mean_s", "generate", "train",
            "sync", "idle", "slot_fill_mean", "bubble_ratio_mean", "tokens_per_s",
            "reward_mean_last20", "agreement_check_gap", "time_to_target_s"]
    rows = []
    for d in run_dirs:
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        split = s.get("gpu_time_split_pct") or {}
        row = {"run": d.name, **{k: s.get(k) for k in cols}, **split}
        row["time_to_target_s"] = _time_to_target(d, target) if target is not None else None
        evals = s.get("eval_accuracy") or {}
        if evals:
            row.update({f"eval:{k}": v for k, v in evals[max(evals, key=int)].items()})
        rows.append(row)
    keys = ["run", *cols, *sorted({k for r in rows for k in r if k.startswith("eval:")})]
    typer.echo("\t".join(keys))
    for r in rows:
        typer.echo("\t".join(_fmt(r.get(k)) for k in keys))


@app.command()
def profile(
    command: list[str] = typer.Argument(..., help="Command to run, after `--`."),
    name: str = typer.Option(None, help="Run name (default: timestamp)."),
    output_dir: Path = typer.Option(Path("runs"), help="Parent directory for runs."),
) -> None:
    """Measure any command with NVML sampling and a wall clock."""
    name = name or datetime.now().strftime("profile_%Y%m%d_%H%M%S")
    run_dir = output_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    sampler = NvmlSampler(run_dir / "gpu.jsonl")
    if sampler.unavailable:
        typer.echo(f"warning: {sampler.unavailable}", err=True)
    sampler.start()
    t0 = time.monotonic()
    try:
        exit_code = subprocess.run(command).returncode
    except FileNotFoundError:
        typer.echo(f"command not found: {command[0]}", err=True)
        exit_code = 127
    except KeyboardInterrupt:
        exit_code = 130
    wall = time.monotonic() - t0
    samples = sampler.stop()
    write_json(
        run_dir / "summary.json",
        profile_summary(command, exit_code, wall, samples, sampler.unavailable),
    )
    typer.echo(f"wrote {run_dir / 'gpu.jsonl'} and {run_dir / 'summary.json'}", err=True)
    raise typer.Exit(exit_code)


if __name__ == "__main__":
    app()
