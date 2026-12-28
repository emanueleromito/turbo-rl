"""One arm of the turbo-rl comparison on Modal, one seed per call.

This costs money. Nothing here runs unless you call `modal run`.

    modal run --detach scripts/modal_run.py --arm A --seed 1         # pilot GRPO (TRL), profiled
    modal run --detach scripts/modal_run.py --arm B --seed 1         # turbo-rl strict
    modal run --detach scripts/modal_run.py --arm C --seed 1         # turbo-rl carryover
    modal run --detach scripts/modal_run.py --arm sync --seed 1      # turbo-rl, synchronous
    modal run --detach scripts/modal_run.py --arm B-lora --seed 1    # strict with LoRA: C's control
    modal run --detach scripts/modal_run.py --arm adaptive --seed 1  # strict, adaptive selector
    modal run --detach scripts/modal_run.py --arm B --gpus 2         # goes to armB2-s1
    modal run --detach scripts/modal_run.py --arm B --steps 50       # speed only, no evals
    modal run --detach scripts/modal_run.py --arm B --dtype bf16     # goes to armB-s1-bf16
    modal run scripts/modal_run.py --arm big-download                # CPU only: fetch the 4B model
    modal run --detach scripts/modal_run.py --arm big-turbo          # Qwen3-4B carryover, no evals
    modal run --detach scripts/modal_run.py --arm big-turbo-zero     # also trains zero-adv. groups
    modal run --detach scripts/modal_run.py --arm big-trl            # the same setting in TRL
    modal run --detach scripts/modal_run.py --arm big-trl --gpus 2   # goes to big-trl2-s1-15steps
    modal run --detach scripts/modal_run.py --arm big-trl-sleep      # TRL with vLLM sleep mode
    modal run --detach scripts/modal_run.py --arm big-trl-dapo       # TRL, zero-adv. rows skipped
    modal run --detach scripts/modal_run.py --arm big-trl-async --gpus 2  # AsyncGRPOTrainer:
                                                     # vLLM server on GPU 0, trainer on GPU 1
    modal run --detach scripts/modal_run.py --arm gpu-test           # tests/test_gpu.py
    modal run --detach scripts/modal_run.py --arm two-machines       # 2 machines x 8 H100
    modal volume get turbo-rl-runs /runs/armA-s1 _local/modal_runs

The image is the pilot's (rlvr-taskgen `experiments/multilingual-rl/code/modal_train.py`) plus this
repo, and is the same for every arm. Results go to the `turbo-rl-runs` volume under
/runs/arm<arm><gpus if more than 1>-s<seed><-Nsteps with --steps><-dtype with --dtype>/;
`times.json` there keeps model download, training and each eval apart. turbo-rl's own eval is off
here: the pilot's evals cover the same tasks. Every run has a timeout (TIMEOUTS), which caps what
it can cost.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

REMOTE = "/root/turbo-rl"
REMOTE_TASKGEN = "/root/rlvr-taskgen"
_here = Path(__file__).resolve().parents
_local = len(_here) > 1 and (_here[1] / "src" / "turbo_rl").is_dir()
ROOT = _here[1] if _local else Path(REMOTE)  # in the container this file sits in /root


def _find_taskgen(root: Path) -> Path:
    """$TURBO_RL_TASKGEN_DIR, else the first `rlvr-taskgen` beside turbo-rl or a parent of it
    (a git worktree sits under turbo-rl/.claude/worktrees/)."""
    if os.environ.get("TURBO_RL_TASKGEN_DIR"):
        return Path(os.environ["TURBO_RL_TASKGEN_DIR"])
    for parent in root.parents:
        if (parent / "rlvr-taskgen").is_dir():
            return parent / "rlvr-taskgen"
    return root.parent / "rlvr-taskgen"


TASKGEN = _find_taskgen(ROOT) if _local else Path(REMOTE_TASKGEN)

# Copied from the pilot's modal_train.py, unchanged.
VLLM_VERSION = "0.35.0"
TRL_VERSION = "1.20.0"
FASTTEXT = "fasttext-wheel==0.9.2"
# QLoRA (model.quantize); not in the pilot's image
QLORA = ("bitsandbytes==0.51.0", "vllm-bnb-plugin==0.0.3")
GPU = "L4"
BASE = ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd")
LID_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
IGNORE = ["_local", ".git", "**/__pycache__", ".claude", ".venv", "runs",
          "**/.ruff_cache", "**/.pytest_cache"]

CONFIGS = {"B": "configs/pilot_strict.yaml", "C": "configs/pilot_carryover.yaml",
           "sync": "configs/pilot_sync.yaml", "B-lora": "configs/pilot_strict.yaml",
           "adaptive": "configs/pilot_strict.yaml"}
CHANGES = {"B-lora": {"model": {"lora": {"enabled": True, "rank": 32, "alpha": 64}}},
           "adaptive": {"tasks": {"selector": "adaptive"}}}
PILOT_TRAIN = ["--arm", "multi", "--n-items", "240", "--seed", "42",
               "--min-reasoning-chars", "50", "--mask-truncated"]
FULL_STEPS = 200
# The bigger speed comparison: both arms read one config, on 80 GB GPUs (1 or 2).
BIG_GPU = "A100-80GB"
BIG_CONFIG = "configs/big_carryover.yaml"
BIG = ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c")
# TRL arms: scripts/train_trl.py --baseline <value>
TRL_BASELINES = {"big-trl": "colocate", "big-trl-sleep": "sleep", "big-trl-dapo": "dapo",
                 "big-trl-async": "async"}
BIG_ARMS = ("big-turbo", "big-turbo-zero", *TRL_BASELINES)
BIG_STEPS = 15
BIG_MAX_GPUS = 2
# Two machines that reach each other (Modal's multi-node clusters, which may need access):
# each container must take every GPU of its host, so this is 2 x 8 GPUs, one worker per GPU,
# the controller in the first container.
TWO_GPUS_PER_HOST = 8
TWO_GPU = f"H100:{TWO_GPUS_PER_HOST}"
TWO_STEPS = 20
TWO_PORT = 5555
# Seconds. A full pilot run took about 1.5 h with its evals.
TIMEOUTS = {"gpu-test": 3600, "short": 45 * 60, "full": 3 * 3600, "big": 35 * 60,
            "two": 40 * 60}
EVAL_COMMON = ["--seed", "42", "--max-tokens", "1024"]
PILOT_EVALS = {
    "eval": ["--n", "30", "--languages", "all", *EVAL_COMMON],
    "eval_heldout": ["--n", "30", "--languages", "all", "--tasks", "heldout", *EVAL_COMMON],
    "eval_gsm8kx": ["--n", "250", *EVAL_COMMON],
}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"vllm=={VLLM_VERSION}", f"trl=={TRL_VERSION}", FASTTEXT, *QLORA)
    .add_local_dir(TASKGEN, REMOTE_TASKGEN, copy=True, ignore=IGNORE)
    .run_commands(f"pip install -e {REMOTE_TASKGEN}")
    .add_local_dir(ROOT, REMOTE, copy=True, ignore=IGNORE)
    .run_commands(f"pip install -e '{REMOTE}[dev]'")
)
volume = modal.Volume.from_name("turbo-rl-runs", create_if_missing=True)
app = modal.App("turbo-rl", image=image)


def _sh(cmd: list[str], env: dict, cwd: str | None = None) -> int:
    proc = subprocess.Popen(cmd, env=env, cwd=cwd)
    while True:  # commit every 2 minutes so partial output survives a stop
        try:
            rc = proc.wait(timeout=120)
            break
        except subprocess.TimeoutExpired:
            volume.commit()
    volume.commit()
    return rc


def _override(src: Path, dst: Path, name: str, seed: int, steps: int, model: str,
              changes: dict, dtype: str = "") -> None:
    import yaml

    cfg = yaml.safe_load(src.read_text(encoding="utf-8")) or {}
    if cfg.get("model", {}).get("name", BASE[0]) != BASE[0]:
        raise SystemExit(f"{src} names a model other than {BASE[0]}")
    cfg.setdefault("run", {}).update(name=name, seed=seed, steps=steps, output_dir="/vol/runs")
    # pinned local snapshot instead of a hub name; a revision would not apply to a local path
    cfg.setdefault("model", {}).update(name=model, revision=None)
    if dtype:  # else the config's own
        cfg["model"]["dtype"] = dtype
    cfg.setdefault("eval", {})["seeds_per_task"] = 0  # the pilot's evals run instead
    for section, values in changes.items():
        cfg.setdefault(section, {}).update(values)
    dst.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


@app.function(gpu=GPU, volumes={"/vol": volume}, timeout=TIMEOUTS["full"])
def run(arm: str, seed: int, gpus: int = 1, steps: int = FULL_STEPS,
        dtype: str = "") -> str:
    import os
    import urllib.request

    from huggingface_hub import snapshot_download

    os.environ["HF_HOME"] = "/vol/hf"
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
           "PYTHONPATH": f"{REMOTE_TASKGEN}:{REMOTE_TASKGEN}/envs/rlvr_taskgen_env"}
    t0 = time.time()
    base = snapshot_download(BASE[0], revision=BASE[1])
    times = {"startup_s": round(time.time() - t0)}
    if arm == "gpu-test":
        env["TURBO_RL_TEST_MODEL"] = base
        rc = _sh(["python", "-m", "pytest", "tests/test_gpu.py", "-q", "-rs"], env, cwd=REMOTE)
        if rc:
            raise RuntimeError(f"gpu-test exited with {rc}")
        return "gpu-test passed"

    short = steps < FULL_STEPS
    name = f"arm{arm}{gpus if gpus > 1 else ''}-s{seed}{f'-{steps}steps' if short else ''}"
    name += f"-{dtype}" if dtype else ""
    out = Path("/vol/runs") / name
    out.mkdir(parents=True, exist_ok=True)

    code = f"{REMOTE_TASKGEN}/experiments/multilingual-rl/code"
    t0 = time.time()
    if arm == "A":
        train = ["python", f"{code}/train_grpo.py", "--model", base, "--out", str(out / "train"),
                 *PILOT_TRAIN, "--max-steps", str(steps), "--train-seed", str(seed)]
        rc = _sh(["turbo-rl", "profile", "--name", name, "--output-dir", "/vol/runs", "--",
                  *train], env)
    else:
        cfg = Path("/tmp") / f"{name}.yaml"
        src, changes = Path(REMOTE) / CONFIGS[arm], CHANGES.get(arm, {})
        _override(src, cfg, name, seed, steps, base, changes, dtype)
        rc = _sh(["turbo-rl", "train", str(cfg)], env, cwd=REMOTE)
    times["train_s"] = round(time.time() - t0)
    if rc:
        (out / "times.json").write_text(json.dumps(times) + "\n")
        volume.commit()
        raise RuntimeError(f"{name}: training exited with {rc}")

    # The pilot's three evals, as in its modal_train.py, on every arm's final weights.
    weights = out / "train" / "model" if arm == "A" else out / "final"
    model = str(weights)
    if short:  # a speed run: no evals, weights not kept
        shutil.rmtree(weights)
        (out / "times.json").write_text(json.dumps(times) + "\n")
        volume.commit()
        return f"{name}: {times}"
    try:
        lid = Path("/vol/lid.176.bin")
        t0 = time.time()
        if not lid.exists():
            urllib.request.urlretrieve(LID_URL, lid)
        times["lid_download_s"] = round(time.time() - t0)
        for ev, args in PILOT_EVALS.items():
            t0 = time.time()
            if ev == "eval_gsm8kx":  # eval_gsm8kx.py downloads GSM8K-X into --data itself
                cmd = ["python", f"{code}/eval_gsm8kx.py", "--data", "/vol/gsm8kx"]
            else:
                cmd = ["python", f"{code}/eval_lang_gap.py", "--lid", str(lid)]
            rc = _sh([*cmd, "--model", model, "--out", str(out / ev), *args], env)
            times[f"{ev}_s"] = round(time.time() - t0)
            if rc:
                raise RuntimeError(f"{name}: {ev} exited with {rc}")
        shutil.rmtree(weights)  # as the pilot: weights are not kept
    finally:
        (out / "times.json").write_text(json.dumps(times) + "\n")
        volume.commit()
    return f"{name}: {times}"


@app.function(volumes={"/vol": volume}, timeout=1800)
def download_big() -> str:
    """Put the 4B model on the volume from a CPU container, so no GPU is paid to wait for it."""
    import os

    os.environ["HF_HOME"] = "/vol/hf"
    from huggingface_hub import snapshot_download

    path = snapshot_download(BIG[0], revision=BIG[1])
    volume.commit()
    return path


def _big_config(src: Path, dst: Path, name: str, seed: int, steps: int, model: str,
                train: dict | None = None) -> None:
    import yaml

    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
    if (cfg["model"]["name"], cfg["model"]["revision"]) != BIG:
        raise SystemExit(f"{src} names a model other than {BIG}")
    cfg["run"].update(name=name, seed=seed, steps=steps, output_dir="/vol/runs")
    cfg["model"].update(name=model, revision=None)
    cfg["train"].update(train or {})
    dst.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


@app.function(gpu=BIG_GPU, volumes={"/vol": volume}, timeout=TIMEOUTS["big"])
def run_big(arm: str, seed: int, steps: int, gpus: int = 1) -> str:
    """Speed only: no evals, no weights kept. Step times reach the volume while it runs."""
    import os

    os.environ["HF_HOME"] = "/vol/hf"
    from huggingface_hub import snapshot_download

    base = snapshot_download(BIG[0], revision=BIG[1], local_files_only=True)
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
           "PYTHONPATH": f"{REMOTE_TASKGEN}:{REMOTE_TASKGEN}/envs/rlvr_taskgen_env"}
    name = f"{arm}{gpus if gpus > 1 else ''}-s{seed}-{steps}steps"
    out = Path("/vol/runs") / name
    out.mkdir(parents=True, exist_ok=True)
    cfg = Path("/tmp") / f"{name}.yaml"
    train = {"train_zero_advantage": True} if arm == "big-turbo-zero" else {}
    _big_config(Path(REMOTE) / BIG_CONFIG, cfg, name, seed, steps, base, train)
    server = None
    if arm in TRL_BASELINES:
        baseline = TRL_BASELINES[arm]
        trl = [f"{REMOTE}/scripts/train_trl.py", str(cfg), "--model", base,
               "--out", str(out / "train"), "--taskgen", REMOTE_TASKGEN, "--baseline", baseline]
        if baseline == "async":  # the server on GPU 0, the one trainer process on GPU 1
            server = subprocess.Popen(["python", *trl, "--serve"], cwd=REMOTE,
                                      env={**env, "CUDA_VISIBLE_DEVICES": "0"})
            env = {**env, "CUDA_VISIBLE_DEVICES": "1"}  # the profiler's NVML still sees both
            launch = ["python"]
        else:
            launch = ["torchrun", "--nproc_per_node", str(gpus)] if gpus > 1 else ["python"]
        cmd = ["turbo-rl", "profile", "--name", name, "--output-dir", "/vol/runs", "--",
               *launch, *trl]
    else:  # turbo-rl puts one engine and one trainer rank on every GPU it sees
        cmd = ["turbo-rl", "train", str(cfg)]
    t0 = time.time()
    try:  # the async trainer waits for the server itself (vllm_server_timeout)
        rc = _sh(cmd, env, cwd=REMOTE)
    finally:
        if server is not None:
            server.terminate()
            server.wait(60)
    times = {"train_s": round(time.time() - t0), "exit": rc, "gpus": gpus}
    (out / "times.json").write_text(json.dumps(times) + "\n")
    volume.commit()
    if rc:
        raise RuntimeError(f"{name}: training exited with {rc}")
    return f"{name}: {times}"


def _wait_for_port(host: str, port: int, timeout_s: float) -> None:
    """A worker gives up 30 s after it starts without a controller, so start it only once the
    controller listens."""
    import socket

    end = time.monotonic() + timeout_s
    while True:
        try:
            socket.create_connection((host, port), timeout=5).close()
            return
        except OSError:
            if time.monotonic() > end:
                raise
            time.sleep(2)


def run_two(seed: int, steps: int, token: str) -> str:
    """turbo-rl strict across two machines with `cluster.launcher: external`: every container
    starts one worker per GPU, the first also runs the controller. Speed only, no evals."""
    import os

    cluster = modal.Cluster.from_context()
    rank, ips = cluster.container_rank(), cluster.container_ips("ipv4")
    os.environ["HF_HOME"] = "/vol/hf" if rank == 0 else "/tmp/hf"  # one writer on the volume
    from huggingface_hub import snapshot_download

    base = snapshot_download(BASE[0], revision=BASE[1])
    env = {**os.environ, "TURBO_RL_TOKEN": token, "PYTORCH_CUDA_ALLOC_CONF":
           "expandable_segments:True",
           "PYTHONPATH": f"{REMOTE_TASKGEN}:{REMOTE_TASKGEN}/envs/rlvr_taskgen_env"}
    name = f"two-machines-s{seed}-{steps}steps"
    out = Path("/vol/runs") / name
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        cfg = Path("/tmp") / f"{name}.yaml"
        _override(Path(REMOTE) / CONFIGS["B"], cfg, name, seed, steps, base,
                  {"cluster": {"launcher": "external",
                               "workers": len(ips) * TWO_GPUS_PER_HOST,
                               "controller_port": TWO_PORT}})
        t0 = time.time()
        controller = subprocess.Popen(["turbo-rl", "train", str(cfg)], env=env, cwd=REMOTE)
    _wait_for_port(ips[0], TWO_PORT, 600)
    workers = [subprocess.Popen(["turbo-rl", "worker", "--controller", f"{ips[0]}:{TWO_PORT}",
                                 "--gpu", str(i)], env=env, cwd=REMOTE)
               for i in range(TWO_GPUS_PER_HOST)]
    if rank:
        return f"container {rank}: workers exited with {[w.wait() for w in workers]}"
    while True:  # commit every 2 minutes so partial output survives a stop
        try:
            rc = controller.wait(timeout=120)
            break
        except subprocess.TimeoutExpired:
            volume.commit()
    times = {"train_s": round(time.time() - t0), "exit": rc, "machines": len(ips),
             "gpus": len(ips) * TWO_GPUS_PER_HOST}
    (out / "times.json").write_text(json.dumps(times) + "\n")
    volume.commit()
    for w in workers:
        w.wait(120)
    if rc:
        raise RuntimeError(f"{name}: training exited with {rc}")
    return f"{name}: {times}"


# Modal checks every registered function against the workspace's GPU limit, so a workspace below
# 16 GPUs could run no arm at all if this one were always registered.
if not _local or any("two-machines" in a for a in sys.argv):
    run_two = app.function(gpu=TWO_GPU, volumes={"/vol": volume}, timeout=TIMEOUTS["two"])(
        modal.clustered(size=2)(run_two))


@app.local_entrypoint()
def main(arm: str, seed: int = 1, gpus: int = 1, steps: int = FULL_STEPS,
         dtype: str = ""):
    if arm == "big-download":
        print(download_big.remote())
        return
    if arm == "two-machines":
        import secrets

        print(run_two.remote(seed, min(steps, TWO_STEPS), secrets.token_hex(32)))
        return
    if arm in BIG_ARMS:
        if not 1 <= gpus <= BIG_MAX_GPUS or dtype or steps < 1:
            raise SystemExit(f"the big arms run on 1 to {BIG_MAX_GPUS} GPUs, in bf16, "
                             "for at least 1 step")
        if arm == "big-trl-async" and gpus != 2:
            raise SystemExit("big-trl-async needs --gpus 2: one for the vLLM server, one for "
                             "the trainer")
        fn = run_big.with_options(gpu=BIG_GPU if gpus == 1 else f"{BIG_GPU}:{gpus}")
        print(fn.remote(arm, seed, min(steps, BIG_STEPS), gpus))
        return
    if arm not in ("A", "gpu-test", *CONFIGS):
        raise SystemExit(f"--arm must be A, gpu-test, big-download, "
                         f"{', '.join([*BIG_ARMS, *CONFIGS])}")
    if gpus > 1 and arm not in CONFIGS:
        raise SystemExit(f"arm {arm} runs on one GPU")
    if not 0 < steps <= FULL_STEPS:
        raise SystemExit(f"--steps must be from 1 to {FULL_STEPS}")
    if dtype and (dtype not in ("bf16", "fp16") or arm not in CONFIGS):
        raise SystemExit("--dtype is bf16 or fp16, for a turbo-rl arm (default: its config's)")
    kind = "gpu-test" if arm == "gpu-test" else "short" if steps < FULL_STEPS else "full"
    fn = run.with_options(gpu=GPU if gpus == 1 else f"{GPU}:{gpus}", timeout=TIMEOUTS[kind])
    print(fn.remote(arm, seed, gpus, steps, dtype))
