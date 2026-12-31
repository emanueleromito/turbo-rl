"""Step loop: the scheduler runs each step, the controller logs, evaluates and checkpoints.

Before the first update, the agreement check compares engine and trainer log-probabilities.
Above `check.agreement_max_gap` it stops the run with `loss.mismatch: stop` (or a NaN gap) and
only warns with `correct` or `warn`. It runs again on a resume or restart from a checkpoint, where
a gap above the max only warns (a NaN gap still stops). The gap of each step is logged, with a
warning above the max.

Checkpoints hold named states (trainer, sampler, selector, scheduler, rng); a new component adds
its own name. A lost worker raises WorkerLost; with `cluster.max_restarts` the run relaunches the
workers and goes on from the last checkpoint, trying the start again for up to
`cluster.restart_wait_seconds`. With `control.enabled`, commands from the control API
(control.py) apply between steps. With `TURBO_RL_HEARTBEAT_URL`, a monitoring address is
requested as the run makes progress (heartbeat.py).
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import shutil
import subprocess
import time
import warnings
from functools import partial
from pathlib import Path

import torch
import yaml

from turbo_rl.buffer import lagged_token_share
from turbo_rl.cluster.checkpoint import Checkpointer, load_checkpoint
from turbo_rl.cluster.remote import RemoteRun
from turbo_rl.cluster.transport import WorkerLost
from turbo_rl.control import Control, check_token
from turbo_rl.eval import eval_sets, evaluate, sample_record, split_means
from turbo_rl.heartbeat import Heartbeat, url_from_env
from turbo_rl.loggers import check_available, make_logger
from turbo_rl.profiler.events import EventRecorder
from turbo_rl.profiler.nvml import NvmlSampler
from turbo_rl.profiler.summary import nvml_summary, run_summary, write_json
from turbo_rl.rewards.guards import make_guards
from turbo_rl.rewards.pool import RewardPool, score_group
from turbo_rl.scheduler import CarryoverScheduler, StrictScheduler, request_seed
from turbo_rl.selector import make_selector
from turbo_rl.tasks.base import TrainSampler, eval_seeds
from turbo_rl.trainer.ddp import Trainer, _gaps

SLOT_PERIOD_S = 0.1
PAUSE_POLL_S = 0.1
LOST_WAIT_S = 5.0  # after an error, how long to wait for the hub to see a lost worker
RESTART_PAUSE_S = 10.0  # between two tries to start the workers again


def make_remote(cfg) -> RemoteRun | None:
    """The run's folder under `cluster.checkpoint_url`, or None without that key."""
    if cfg.cluster.checkpoint_url is None:
        return None
    return RemoteRun(cfg.cluster.checkpoint_url, cfg.run.name, cfg.cluster.keep_checkpoints)


def check_implemented(cfg) -> None:
    """Fail at start for settings that cannot run."""
    check_available(cfg)
    url_from_env()  # a bad heartbeat address fails here
    if cfg.control.enabled:
        check_token()
    if cfg.cluster.keep_checkpoints < 1:
        raise ValueError("cluster.keep_checkpoints must be >= 1")
    if cfg.cluster.max_restarts < 0:
        raise ValueError("cluster.max_restarts must be >= 0")
    make_remote(cfg)  # a missing package fails here
    if cfg.cluster.launcher == "ray":
        from turbo_rl.cluster.ray_launcher import check_ray

        check_ray(cfg)
    if cfg.cluster.launcher == "kubernetes":
        from turbo_rl.cluster.kubernetes import check_kubernetes

        check_kubernetes(cfg)
    if cfg.mode == "carryover" and not (cfg.model.lora.enabled or cfg.train.carryover_drain):
        raise ValueError("mode carryover needs model.lora.enabled or train.carryover_drain: "
                         "running answers finish on the weights they started with")
    if cfg.rollout.speculative_ngram_tokens < 0:
        raise ValueError("rollout.speculative_ngram_tokens must be >= 0")
    if cfg.rollout.speculative_ngram_tokens and cfg.rollout.backend != "vllm":
        raise ValueError("rollout.speculative_ngram_tokens needs rollout.backend vllm")


def count_params(cfg) -> int | None:
    """Parameters of the base model, counted on the meta device (no weights loaded)."""
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        config = AutoConfig.from_pretrained(cfg.model.name, revision=cfg.model.revision)
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(config)
    except Exception as exc:  # the summary is still written, without the FLOP figures
        warnings.warn(f"could not count the model's parameters: {exc}")
        return None
    return sum(p.numel() for p in model.parameters())


def make_source(cfg):
    """The task source named by `tasks.source`."""
    if cfg.tasks.source == "jsonl":
        from turbo_rl.tasks.jsonl import JsonlSource

        if not cfg.tasks.path:
            raise ValueError("tasks.source jsonl needs tasks.path")
        return JsonlSource(cfg.tasks.path)
    if cfg.tasks.source == "verifiers":
        from turbo_rl.tasks.verifiers_env import VerifiersSource

        return VerifiersSource(cfg.tasks.verifiers)
    from turbo_rl.tasks.python_source import PythonSource

    return PythonSource(cfg.tasks.source, cfg.tasks.args)


def make_engine(cfg, tokenizer):
    """The engine named by `rollout.backend`."""
    if cfg.rollout.backend == "hf":
        from turbo_rl.engine.hf import HFEngine

        return HFEngine(cfg, tokenizer)
    from turbo_rl.engine.vllm import VLLMEngine

    return VLLMEngine(cfg, tokenizer)


def make_backends(cfg, tokenizer):
    """(engine, trainer) of the run."""
    # Cluster: one worker per GPU, on this machine or on several.
    if cfg.cluster.launcher != "local" or torch.cuda.device_count() > 1:
        from turbo_rl.cluster.launcher import make_cluster

        return make_cluster(cfg, tokenizer)
    trainer = Trainer(cfg, tokenizer)
    return make_engine(cfg, tokenizer), trainer


async def _start_backends(cfg, tokenizer, wait_s: float, restart: int):
    """`make_backends`, tried again after a failed start until `wait_s` seconds have passed.
    The error raised after a wait has `gave_up` set: it ends the run, also if it is a WorkerLost."""
    deadline = time.monotonic() + wait_s
    tries = 0
    while True:
        try:
            return make_backends(cfg, tokenizer)
        except (RuntimeError, OSError, subprocess.SubprocessError) as e:
            tries += 1
            if time.monotonic() >= deadline:
                e.gave_up = wait_s > 0
                raise
            # both numbers in the message, or Python shows a repeated warning only once
            warnings.warn(f"restart {restart}: try {tries} to start the workers again failed: "
                          f"{type(e).__name__}: {e}")
        await asyncio.sleep(RESTART_PAUSE_S)


def load_tokenizer(cfg):
    """The model's tokenizer."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(cfg.model.name, revision=cfg.model.revision)


def train_tasks(cfg, source) -> list[str]:
    """The tasks to train on: `tasks.train_tasks`, or every task that is not held out."""
    held = cfg.tasks.held_out_tasks
    return cfg.tasks.train_tasks or [t for t in source.tasks() if t not in held]


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() or None


async def _sample_slots(rec: EventRecorder, engine) -> None:
    while True:
        rec.sample_slots(0, engine.busy_slots(), engine.max_slots)
        await asyncio.sleep(SLOT_PERIOD_S)


async def agreement_check(cfg, engine, trainer, problems, resumed: bool = False) -> float:
    """Mean |engine - trainer| log-probability over `check.agreement_samples` answers.
    On a `resumed` run, a gap above the maximum only warns; NaN and no tokens still stop."""
    g = cfg.rollout.group_size
    k = math.ceil(cfg.check.agreement_samples / g)
    groups = await asyncio.gather(*[
        engine.generate(next(problems), g, -(j + 1), request_seed(cfg.run.seed, 0, j))
        for j in range(k)])
    done = [r for grp in groups for r in grp][: cfg.check.agreement_samples]
    done = [r for r in done if r.token_ids]
    gaps = _gaps(trainer.logps(done), done)
    if not gaps:  # no tokens to compare: the check cannot pass
        raise RuntimeError("agreement check failed: the engine returned no tokens")
    gap = sum(gaps) / len(gaps)
    if not gap <= cfg.check.agreement_max_gap:  # also stops on NaN
        msg = (f"agreement check failed: mean |engine - trainer| log-prob {gap:.4f} nats > "
               f"{cfg.check.agreement_max_gap} over {len(gaps)} tokens of {len(done)} answers")
        if math.isnan(gap) or (cfg.loss.mismatch == "stop" and not resumed):
            raise RuntimeError(msg)
        # loss.mismatch: correct weights the loss by pi_trainer / pi_engine; warn only reports.
        # A resumed run has trained weights, and a gap that grew in training never stops a run.
        why = "on a resumed run" if resumed else f"with loss.mismatch={cfg.loss.mismatch}"
        warnings.warn(f"{msg}; going on {why}")
    return gap


def _step_record(cfg, step, result, queued: int) -> dict:
    groups, train_out = result.groups, result.train_out
    flat = [r for grp in groups for r in grp]
    scored = groups + result.zero_groups  # refill: the dropped groups count here too
    rewards = [r.reward for grp in scored for r in grp]
    same = sum(len({r.reward for r in grp}) == 1 for grp in scored)
    logprobs = [lp for grp in scored for r in grp for lp in r.logprobs]
    gap = train_out["agreement_gap"]
    if gap is not None and gap > cfg.check.agreement_max_gap:
        warnings.warn(f"step {step}: agreement gap {gap:.4f} nats > {cfg.check.agreement_max_gap}")
    return {
        "step": step,
        "reward_mean": sum(rewards) / len(rewards),
        "zero_variance_share": same / len(scored),
        "truncated_share": sum(r.finish_reason == "length" for r in flat) / len(flat),
        "completion_tokens_mean": sum(len(r.token_ids) for r in flat) / len(flat),
        "lagged_token_share": lagged_token_share(flat, result.version),
        "entropy_mean": -sum(logprobs) / len(logprobs) if logprobs else None,
        **train_out,
        "weight_version": result.version,
        **result.stats(),
        "queued_prompts": queued,
        "prompts": [[grp[0].problem.task, grp[0].problem.seed, grp[0].problem.language]
                    for grp in groups],
    }


def _jsonl(path: Path) -> list[dict]:
    """The complete lines of a file; a killed run can leave half a line at the end."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return out


def _append(path: Path, rows: list[dict]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def _keep_until(path: Path, step: int) -> list[dict]:
    """Drop the records a resumed run is about to write again; return the others."""
    rows = [r for r in _jsonl(path) if r["step"] <= step and not r.get("rerun")]
    path.write_text("", encoding="utf-8")
    _append(path, rows)
    return rows


def _rng_state() -> dict:
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


async def _run_step(scheduler, engine, step: int) -> tuple:
    """(StepResult, step metrics) of one step."""
    rec = EventRecorder()
    rec.begin_step(step)
    if hasattr(engine, "merge_events"):  # the workers time themselves
        result = await scheduler.run_step(step, EventRecorder())
        engine.merge_events(rec)
    else:
        slots = asyncio.create_task(_sample_slots(rec, engine))
        try:
            result = await scheduler.run_step(step, rec)
        finally:
            slots.cancel()
    rec.add_tokens(sum(len(r.token_ids) for grp in result.groups for r in grp))
    rec.end_step(step)
    return result, rec.step_metrics()[0]


def _save_final(trainer, path: Path) -> None:
    """Save the trained model. Under LoRA, the adapter goes to `adapter/` in peft's format and
    the full model with the adapter merged in beside it; under QLoRA the adapter alone, since a
    merge into 4-bit weights would round them. An earlier `path` is removed first, unless it is
    the base model. The trainer ends here."""
    if hasattr(trainer, "save_pretrained"):  # cluster: a worker holds the model
        trainer.save_pretrained(path)
        return
    # files of an earlier save with other settings would stay beside the new ones
    if path.exists() and Path(trainer.cfg.model.name).resolve() != path.resolve():
        shutil.rmtree(path)
    model = trainer.model
    if trainer.peft is not None:
        base = trainer.cfg.model
        lora = model.peft_config["default"]
        lora.base_model_name_or_path, lora.revision = base.name, base.revision
        # False: the default may query the hub to see whether the embeddings were resized
        model.save_pretrained(path / "adapter", save_embedding_layers=False)
        if base.quantize != "none":
            return
        model = model.merge_and_unload()
    model.save_pretrained(path)


def _load_states(states: dict, saved: dict) -> None:
    """Load each named state the checkpoint has; a name it lacks keeps its fresh state."""
    for name, obj in states.items():
        if obj is not None and saved.get(name) is not None:
            obj.load_state_dict(saved[name])


def _apply(cfg, trainer, changes: dict) -> None:
    """Config changes from the control API (keys checked in control.KEYS)."""
    for key, value in changes.items():
        section, name = key.split(".")
        setattr(getattr(cfg, section), name, value)
        if key == "train.learning_rate":
            trainer.set_learning_rate(value)


async def _between_steps(control, cfg, trainer, step: int, checkpoint, saved: bool,
                         heartbeat: Heartbeat) -> bool:
    """Apply the control commands that came in during the step; hold here while paused.
    Returns whether a checkpoint of `step` exists now."""
    control.step = step
    paused = False
    while True:
        changes = control.take_sets()
        if changes:
            _apply(cfg, trainer, changes)
            control.applied(step, changes)
        if control.take_checkpoint():
            if not saved:
                checkpoint(step)
                saved = True
            control.log(step, "checkpoint")
        if control.stop or not control.paused:
            if paused:
                control.log(step, "resume")
            return saved
        if not paused:
            paused = True
            control.log(step, "pause")
        heartbeat.beat()  # a paused run is alive
        await asyncio.sleep(PAUSE_POLL_S)


async def _train(cfg, run_dir: Path, t_start: float, saved: dict | None, log=None,
                 control=None, restarts=(), started: list | None = None,
                 remote: RemoteRun | None = None, heartbeat: Heartbeat | None = None) -> dict:
    """One attempt of the run. `started` gets an entry each time the workers come up."""
    heartbeat = heartbeat or Heartbeat(None)
    source = make_source(cfg)
    tasks = train_tasks(cfg, source)
    seed = cfg.tasks.problem_seed if cfg.tasks.problem_seed is not None else cfg.run.seed
    selector = make_selector(cfg)

    def make_sampler(selector=None):
        return TrainSampler(source, tasks, cfg.tasks.languages, cfg.tasks.items_per_task, seed,
                            cfg.tasks.held_out_tasks, selector=selector,
                            difficulty=cfg.tasks.difficulty)

    sampler = make_sampler(selector)
    sets = eval_sets(cfg, source, tasks)
    guards = make_guards(cfg.rewards, cfg.rollout.max_new_tokens)
    tokenizer = load_tokenizer(cfg)
    sample_tokenizer = tokenizer if cfg.logging.sample_tokens else None
    pool = engine = scheduler = None
    ckpt = Checkpointer(run_dir, cfg.cluster.keep_checkpoints, cfg.cluster.async_checkpoint,
                        remote)
    try:
        pool = RewardPool(source, cfg.rewards.timeout_seconds, "answer_tag" in cfg.rewards.guards)
        # only a restart waits: until the workers have come up once, a wrong config must not wait
        wait_s = cfg.cluster.restart_wait_seconds if started else 0
        engine, trainer = await _start_backends(cfg, tokenizer, wait_s, len(restarts))
        if started is not None:
            started.append(True)
        if saved:
            trainer.load_state_dict(saved["trainer"])
            # after a restart, the checkpoint can be older than a rate set through the control API
            if control and "train.learning_rate" in control.overrides:
                trainer.set_learning_rate(control.overrides["train.learning_rate"])
            engine.load_weights(trainer.version, trainer.weights())
        start_gap = await agreement_check(cfg, engine, trainer, iter(make_sampler()),
                                          resumed=saved is not None)
        heartbeat.beat()
        startup_s = time.monotonic() - t_start - (saved["elapsed_s"] if saved else 0)

        def counters() -> dict:
            old = saved or {}
            return {"reward_timeouts": old.get("reward_timeouts", 0) + pool.timeouts
                    + getattr(engine, "reward_timeouts", 0),
                    "reward_errors": old.get("reward_errors", 0) + pool.errors
                    + getattr(engine, "reward_errors", 0)}

        steps_path, eval_path = run_dir / "steps.jsonl", run_dir / "eval.jsonl"
        samples_path = run_dir / "samples.jsonl"
        records, evals, first = [], {}, 1
        # Named states each checkpoint holds besides the trainer's: {name: object with
        # state_dict and load_state_dict}. The data states load before the scheduler is built,
        # which starts reading the sampler where it stands.
        states = {"sampler": sampler, "selector": selector}
        if saved:
            first = saved["step"] + 1
            records = _keep_until(steps_path, saved["step"])
            rows = _keep_until(eval_path, saved["step"])
            evals = {k: split_means([r for r in rows if r["step"] == k])
                     for k in sorted({r["step"] for r in rows})}
            if samples_path.exists():  # sampling may be off now, or have been off before
                _keep_until(samples_path, saved["step"])
            _load_states(states, saved)
        kind = CarryoverScheduler if cfg.mode == "carryover" else StrictScheduler
        scheduler = kind(cfg, engine, trainer, iter(sampler), partial(score_group, pool, guards))
        states["scheduler"] = scheduler
        if saved:
            _load_states({"scheduler": scheduler}, saved)
            _set_rng_state(saved["rng"])

        def checkpoint(step: int) -> None:
            ckpt.save(step, {
                "step": step, "trainer": trainer.state_dict(),
                **{name: obj.state_dict() for name, obj in states.items() if obj is not None},
                "rng": _rng_state(), "elapsed_s": time.monotonic() - t_start, **counters()})

        async def run_eval(step: int) -> None:
            # between steps nothing loads new weights: the whole eval runs on this version
            samples = []
            rows = await evaluate(cfg, engine, pool, sets, step, scheduler.engine_version,
                                  samples, sample_tokenizer)
            if samples:
                _append(samples_path, samples)
            _append(eval_path, [{**r, "rerun": False} for r in rows])
            evals[step] = split_means(rows)
            if log:
                log.eval(step, evals[step])
            heartbeat.beat()

        if cfg.eval.at_start and not saved:
            await run_eval(0)
        step, stopped = first, None
        while step <= cfg.run.steps:  # run.steps may change through the control API
            result, metrics = await _run_step(scheduler, engine, step)
            if selector:
                for grp in result.groups + result.zero_groups:
                    selector.update(grp[0].problem, [r.reward for r in grp])
                selector.step_done()
            records.append({**_step_record(cfg, step, result, len(scheduler.queue)),
                            **counters(), **metrics})
            _append(steps_path, records[-1:])
            sampled = result.groups[:cfg.logging.sample_groups]
            if sampled:
                _append(samples_path, [sample_record(step, None, r, r.score, r.reward,
                                                     sample_tokenizer)
                                       for grp in sampled for r in grp])
            if log:
                log.step(records[-1])
            heartbeat.beat()
            last = step == cfg.run.steps
            if last and cfg.mode == "carryover":
                await scheduler.drain()
            if step % cfg.eval.every_steps == 0 or last:
                await run_eval(step)
            done = step % cfg.cluster.checkpoint_every_steps == 0
            if done:
                checkpoint(step)
            if control:
                done = await _between_steps(control, cfg, trainer, step, checkpoint, done,
                                            heartbeat)
                if control.stop:
                    if not done:
                        checkpoint(step)
                    control.log(step, "stop")
                    stopped = step
                    break
            step += 1
        ckpt.wait()
        if cfg.run.save_final and stopped is None:  # a stopped run is resumed, not final
            _save_final(trainer, run_dir / "final")
            tokenizer.save_pretrained(run_dir / "final")
        rewards = [r["reward_mean"] for r in records[-20:]]
        return {"metrics": records, "n_gpus": getattr(engine, "world", 1), "startup_s": startup_s,
                "agreement_check_gap": start_gap,
                "reward_mean_last20": sum(rewards) / len(rewards) if rewards else None,
                **counters(), "stopped_at_step": stopped, "problem_seed": seed,
                "train_tasks": tasks,
                "eval_accuracy": evals}
    except Exception as e:
        hub = getattr(engine, "hub", None)
        if not isinstance(e, WorkerLost) and hub is not None and hub.wait_lost(LOST_WAIT_S):
            raise WorkerLost(hub.error) from e  # a rank failed because its peer is gone
        raise
    finally:
        try:
            ckpt.close()
        finally:
            if scheduler:
                scheduler.close()
            if hasattr(engine, "close"):
                engine.close()
            if pool:
                pool.close()


def _fresh_files(run_dir: Path) -> None:
    """Empty the record files and drop the checkpoints of an earlier run under this dir."""
    for name in ("steps.jsonl", "eval.jsonl"):
        (run_dir / name).write_text("", encoding="utf-8")
    for name in ("events.jsonl", "control.jsonl", "samples.jsonl"):
        (run_dir / name).unlink(missing_ok=True)
    for old in (run_dir / "checkpoints").glob("step_*.pt"):
        old.unlink()


def train(cfg, resume=None) -> Path:
    """Run training; write steps.jsonl, gpu.jsonl, eval.jsonl, summary.json under the run dir.
    `resume` is a run dir: training goes on there from its last checkpoint. With
    `cluster.checkpoint_url`, a later checkpoint there is downloaded first.
    The string "auto" resumes in `<run.output_dir>/<run.name>` if there is a checkpoint file for
    it, there or under `cluster.checkpoint_url`, and else starts a new run."""
    check_implemented(cfg)
    saved, elapsed = None, 0.0
    if resume is not None:
        auto = resume == "auto"  # a Path("auto") is a directory
        if auto:
            resume = Path(cfg.run.output_dir) / cfg.run.name
        else:
            resume = Path(resume).resolve()
            cfg.run.output_dir, cfg.run.name = str(resume.parent), resume.name
        remote = make_remote(cfg)
        if remote:  # its errors are raised: an older local state must not be used in silence
            remote.fetch(resume)
        saved = load_checkpoint(resume)
        # auto starts afresh only without any file: a fresh start deletes unreadable ones
        if saved is None and not (auto and not any((resume / "checkpoints").glob("step_*.pt"))):
            raise FileNotFoundError(f"no checkpoint under {resume}")
        elapsed = saved["elapsed_s"] if saved else 0.0
    t_start = time.monotonic() - elapsed  # wall clock includes the time before the checkpoint
    run_dir = Path(cfg.run.output_dir) / cfg.run.name
    remote = make_remote(cfg)  # after a resume has set run.name
    # listing also fails here on wrong credentials
    if saved is None and remote and remote.steps():
        raise FileExistsError(f"{remote.url} already has checkpoints: use another run.name or "
                              f"cluster.checkpoint_url, or delete them yourself")
    run_dir.mkdir(parents=True, exist_ok=True)
    if saved is None:
        _fresh_files(run_dir)
        # not in _fresh_files: a restart from step 0 goes on with the logger that is open
        for name in ("wandb_id.txt", "mlflow_id.txt", "swanlab_id.txt", "logged_steps.json",
                     "summary.json"):
            (run_dir / name).unlink(missing_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=False),
                                         encoding="utf-8")
    log = make_logger(cfg, run_dir)
    control = None
    nvml = NvmlSampler(run_dir / "gpu.jsonl")
    nvml.start(elapsed)
    restarts, started = [], []
    heartbeat = Heartbeat(url_from_env())  # one for all attempts: it warns once per run
    try:
        control = Control(cfg, run_dir) if cfg.control.enabled else None
        while True:
            try:
                out = asyncio.run(_train(cfg, run_dir, t_start, saved, log, control,
                                         restarts, started, remote, heartbeat))
                break
            except WorkerLost as e:
                # gave_up: the last try of a wait, already counted in this restart
                if getattr(e, "gave_up", False) or len(restarts) >= cfg.cluster.max_restarts:
                    raise
                saved = load_checkpoint(run_dir)
                at = saved["step"] if saved else 0
                restarts.append({"after_step": at, "error": str(e)})
                warnings.warn(f"{e}; restart {len(restarts)} of {cfg.cluster.max_restarts}, "
                              f"from {'step ' + str(at) if saved else 'the start'}")
                if saved is None:
                    _fresh_files(run_dir)
    except BaseException:
        if log:
            log.finish()
        raise
    finally:
        samples = nvml.stop()
        heartbeat.close()
        if control:
            control.close()
    wall = time.monotonic() - t_start
    n_gpus = out.pop("n_gpus") if torch.cuda.is_available() else 0
    seeds = eval_seeds(cfg.eval.seeds_per_task)
    summary = {
        **run_summary(out.pop("metrics"), n_gpus, wall, count_params(cfg),
                      cfg.model.lora.enabled, cfg.logging.gpu_peak_tflops),
        **out,
        "restarts": restarts,
        "seeds": {"run": cfg.run.seed, "problems": out["problem_seed"],
                  "eval_first": seeds[0] if seeds else None,
                  "eval_last": seeds[-1] if seeds else None},
        "git_commit": _git_commit(),
        "nvml_unavailable": nvml.unavailable,
        **nvml_summary(samples),
        "config": cfg.model_dump(),
    }
    write_json(run_dir / "summary.json", summary)
    if log:
        log.finish({k: v for k, v in summary.items() if k != "config"})
    return run_dir
