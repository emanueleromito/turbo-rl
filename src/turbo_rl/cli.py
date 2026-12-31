from __future__ import annotations

import contextlib
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import typer

from turbo_rl.config import load_config
from turbo_rl.profiler.nvml import NvmlSampler
from turbo_rl.profiler.summary import profile_summary, write_json
from turbo_rl.report import page, runs_html, table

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
    gpu: str = typer.Option(..., help="Index of the GPU this worker uses, or all for one "
                                      "worker per visible GPU."),
    wait: float = typer.Option(30.0, min=0, metavar="SECONDS",
                               help="How long to wait for the controller's first message."),
) -> None:
    """Run the workers of a multi-GPU run. The run's token is read from TURBO_RL_TOKEN."""
    from turbo_rl.cluster.worker import run_all_workers, run_worker

    if gpu == "all":
        raise typer.Exit(run_all_workers(controller, wait))
    try:
        index = int(gpu)
    except ValueError:
        raise typer.BadParameter(f"expected a GPU index or all, got {gpu!r}",
                                 param_hint="--gpu") from None
    run_worker(controller, index, wait)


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


@app.command()
def report(
    run_dirs: list[Path],
    target: float = typer.Option(None, help="Reward for the time-to-target column."),
    html: Path = typer.Option(None, "--html", metavar="FILE",
                              help="Write an HTML page with the table and curves instead."),
    samples: int = typer.Option(20, min=0, help="With --html: sampled answers per run, 0 = none."),
) -> None:
    """Print the summary table for one or more runs, or write it with curves to an HTML file."""
    if html is not None:
        for d in run_dirs:
            if not d.is_dir():
                typer.echo(f"turbo-rl report: no directory {d}", err=True)
                raise typer.Exit(1)
        body = runs_html(run_dirs, target, samples)
        html.write_text(page("turbo-rl report", body), encoding="utf-8")
        typer.echo(f"wrote {html}")
        return
    keys, rows = table(run_dirs, [d.name for d in run_dirs], target)
    typer.echo("\t".join(keys))
    for r in rows:
        typer.echo("\t".join(r))


@app.command()
def dashboard(
    runs_dir: Path,
    port: int = typer.Option(0, min=0, max=65535, help="Port on 127.0.0.1, 0 = any free one."),
) -> None:
    """Serve a read-only live page of the runs under RUNS_DIR, on this machine only."""
    from turbo_rl.dashboard import Dashboard

    if not runs_dir.is_dir():
        typer.echo(f"turbo-rl dashboard: no directory {runs_dir}", err=True)
        raise typer.Exit(1)
    try:
        server = Dashboard(runs_dir, port)
    except OSError as e:
        typer.echo(f"turbo-rl dashboard: cannot listen on port {port}: {e}", err=True)
        raise typer.Exit(1) from None
    with server, contextlib.suppress(KeyboardInterrupt):
        typer.echo(server.url)
        server.serve_forever()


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
