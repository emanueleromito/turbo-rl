"""Starts one worker per GPU (locally, over SSH, under Slurm, on a Ray cluster or as a Kubernetes
Job, or waits for workers that SkyPilot or another tool starts) and hides them behind the Engine
and Trainer interfaces the controller uses on one GPU.

Workers on the controller's machine get the first ranks, and rank 0 writes the saved model. With
`ssh` and `slurm` the controller machine must be one of the machines that run workers.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import secrets
import shlex
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from turbo_rl.cluster.transport import Hub, local_ip
from turbo_rl.engine.vllm import sample_seed

START_TIMEOUT_S = 600.0
STOP_TIMEOUT_S = 15.0


# -- command lines ---------------------------------------------------------------------------

def worker_command(address: str, gpu: int | str, wait_s: float | None = None) -> list[str]:
    """The command line that starts one worker."""
    argv = [sys.executable, "-m", "turbo_rl.cli", "worker", "--controller", address,
            "--gpu", str(gpu)]
    return argv if wait_s is None else [*argv, "--wait", str(wait_s)]


def ssh_command(host: str, argv: list[str]) -> list[str]:
    """The run token is read from stdin, so it never shows in a process list."""
    remote = (f"read -r TURBO_RL_TOKEN && export TURBO_RL_TOKEN && "
              f"cd {shlex.quote(os.getcwd())} && exec {shlex.join(argv)}")
    return ["ssh", "-o", "BatchMode=yes", host, remote]


def srun_command(address: str, nodes: int, gpus_per_node: int) -> list[str]:
    """One task per GPU; the token travels in the exported environment."""
    argv = shlex.join(worker_command(address, "GPU")[:-1]) + ' "$SLURM_LOCALID"'
    return ["srun", f"--nodes={nodes}", f"--ntasks={nodes * gpus_per_node}",
            f"--ntasks-per-node={gpus_per_node}", "--gpu-bind=none", "--kill-on-bad-exit=1",
            "--export=ALL", "bash", "-c", f"exec {argv}"]


def read_hosts(path) -> list[str]:
    """The hosts in a hosts file. Blank lines and `#` lines are skipped."""
    if not path:
        raise ValueError("cluster.launcher ssh needs cluster.hosts_file")
    lines = [x.strip() for x in Path(path).read_text(encoding="utf-8").splitlines()]
    hosts = [x for x in lines if x and not x.startswith("#")]
    if not hosts:
        raise ValueError(f"no hosts in {path}")
    return hosts


def gpu_count(host: str) -> int:
    """GPUs on a remote machine, one worker each."""
    out = subprocess.run(["ssh", "-o", "BatchMode=yes", host, "nvidia-smi",
                          "--query-gpu=index", "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=60)
    n = len(out.stdout.split())
    if out.returncode or not n:
        raise RuntimeError(f"no GPU found on {host}: {out.stderr.strip() or 'empty list'}")
    return n


def controller_host(hosts: list[str]) -> str:
    """An address of this machine that the other hosts can reach."""
    ips = [local_ip(h.split("@")[-1]) for h in hosts]
    return next((ip for ip in ips if not ip.startswith("127.")), "127.0.0.1")


# -- processes -------------------------------------------------------------------------------

class Processes:
    """The worker processes started from this machine."""

    def __init__(self) -> None:
        self.running: list[tuple[str, subprocess.Popen]] = []  # or objects that act like one

    def add(self, label: str, process) -> None:
        """Watch a process started elsewhere: it needs poll, returncode, wait and kill."""
        self.running.append((label, process))

    def start(self, label: str, argv: list[str], token: str, stdin_token: bool = False) -> None:
        """Start a process with the run token in its environment, or on its stdin."""
        env = dict(os.environ) if stdin_token else {**os.environ, "TURBO_RL_TOKEN": token}
        proc = subprocess.Popen(argv, env=env, text=True,
                                stdin=subprocess.PIPE if stdin_token else subprocess.DEVNULL)
        self.running.append((label, proc))
        if stdin_token:
            # bytes: a text pipe on Windows writes "\r\n", and the remote `read` keeps the "\r"
            proc.stdin.buffer.write(token.encode() + b"\n")
            proc.stdin.close()

    def poll(self) -> str | None:
        """A message naming a process that has exited, or None."""
        for label, proc in self.running:
            if proc.poll() is not None:
                return f"{label} exited with code {proc.returncode}"
        return None

    def stop(self, timeout_s: float) -> None:
        """Wait for the processes to leave on their own, then kill what is left."""
        deadline = time.monotonic() + timeout_s
        for _, proc in self.running:
            try:
                proc.wait(max(deadline - time.monotonic(), 0))
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


# -- the cluster behind the Engine and Trainer interfaces ------------------------------------

class Cluster:
    """The connected workers, their processes and their event logs."""

    def __init__(self, hub: Hub, procs: Processes, run_dir: Path) -> None:
        self.hub, self.procs, self.run_dir = hub, procs, run_dir
        self.events: list[dict] = []  # merged worker logs, in the controller's clock
        self._closed = False
        atexit.register(self.close)

    def fetch_events(self) -> list[dict]:
        """New worker events with timestamps moved to the controller's clock."""
        new = []
        for peer, events in zip(self.hub.peers, self.hub.call_all("events")):
            new += shift_events(peer.rank, events, peer.clock_offset)
        self.events += new
        return new

    def close(self) -> None:
        """Merge the worker logs and stop every worker. Safe to call twice."""
        if self._closed:
            return
        self._closed = True
        atexit.unregister(self.close)
        try:
            if self.hub.peers and not self.hub.error:
                self.fetch_events()
        except RuntimeError as e:  # a worker died just now: stop the rest anyway
            print(f"turbo-rl: worker logs incomplete: {e}", file=sys.stderr)
        finally:
            self.hub.close()
            self.procs.stop(STOP_TIMEOUT_S)
        if self.events:
            with open(self.run_dir / "events.jsonl", "a", encoding="utf-8") as f:
                f.writelines(json.dumps(e) + "\n" for e in
                             sorted(self.events, key=lambda e: e.get("start", e.get("t"))))


def shift_events(rank: int, events: list, offset: float) -> list[dict]:
    """Worker events as records in the controller's clock (`offset` = worker - controller)."""
    out = []
    for kind, *v in events:
        if kind == "interval":
            out.append({"gpu": rank, "kind": v[0], "start": v[1] - offset, "end": v[2] - offset})
        else:
            out.append({"gpu": rank, "kind": "slots", "t": v[0] - offset, "busy": v[1],
                        "max_slots": v[2]})
    return out


@dataclass
class _Part:
    """The siblings of one group that one worker generates."""

    rank: int
    n: int
    future: object


class ClusterEngine:
    """Spreads the siblings of each group over the worker engines. Rollouts come back scored
    (except greedy ones, which are evaluation answers)."""

    def __init__(self, cluster: Cluster, slots: list[int]) -> None:
        self.cluster, self.hub = cluster, cluster.hub
        self.max_slots = sum(slots)
        self.world = len(slots)
        self._load = [0] * self.world  # answers in flight per rank
        self._groups: dict[int, list[_Part]] = {}

    def _split(self, n: int) -> list[tuple[int, int]]:
        """(rank, siblings): equal shares, the remainder to the least loaded ranks."""
        base, extra = divmod(n, self.world)
        order = sorted(range(self.world), key=lambda k: (self._load[k], k))
        shares = [(k, base + (i < extra)) for i, k in enumerate(order)]
        return [(k, c) for k, c in shares if c]

    async def generate(self, problem, n: int, group_id: int, seed: int, greedy: bool = False,
                       max_new_tokens: int | None = None) -> list:
        """Generate `n` answers to one problem, split over the workers."""
        if group_id in self._groups:
            raise ValueError(f"group {group_id} is already generating")
        parts = []
        for i, (rank, count) in enumerate(self._split(n)):
            # Each part gets its own seed, from which the engine derives one seed per sibling.
            body = [problem, count, group_id, sample_seed(seed, i), greedy, max_new_tokens]
            parts.append(_Part(rank, count, self.hub.call(rank, "generate", body)))
            self._load[rank] += count
        self._groups[group_id] = parts
        try:
            results = await asyncio.gather(*[asyncio.wrap_future(p.future) for p in parts])
        except asyncio.CancelledError:
            self.cancel(group_id)
            raise
        finally:
            del self._groups[group_id]
            for p in parts:
                self._load[p.rank] -= p.n
        for p, rollouts in zip(parts, results):
            for r in rollouts:
                r.rank = p.rank  # where it is trained, unless moved to even the counts
        return [r for rollouts in results for r in rollouts]

    def cancel(self, group_id: int) -> None:
        """Stop a group on every worker that generates it."""
        for p in self._groups.get(group_id, []):
            if not p.future.done():
                self.hub.notify(p.rank, "cancel", group_id)

    def progress(self, group_id: int) -> list[tuple[int, bool]] | None:
        """(tokens so far, finished) per sibling, at most one status period old."""
        if group_id not in self._groups:
            return None
        out = []
        for p in self._groups[group_id]:
            if p.future.done() and p.future.exception() is None:
                out += [(len(r.token_ids), True) for r in p.future.result()]
            else:
                seen = self.hub.peers[p.rank].status.get("progress", {}).get(group_id)
                out += [tuple(x) for x in seen] if seen else [(0, False)] * p.n
        return out

    def _status_sum(self, key: str) -> int:
        self.hub.check()
        return sum(p.status.get(key, 0) for p in self.hub.peers)

    def busy_slots(self) -> int:
        """Decode slots in use, over all workers."""
        return self._status_sum("busy")

    @property
    def reward_timeouts(self) -> int:
        """Answers whose scoring timed out, over all workers."""
        return self._status_sum("timeouts")

    @property
    def reward_errors(self) -> int:
        """Answers whose scoring raised an error, over all workers."""
        return self._status_sum("errors")

    def load_weights(self, version: int, weights=None) -> None:
        """Every worker copies the weights of its own trainer rank; `weights` is not used."""
        self.hub.call_all("load_weights", [version] * self.world)

    def unload_version(self, version: int) -> None:
        """Unload a weight version on every worker."""
        self.hub.call_all("unload_version", [version] * self.world)

    def merge_events(self, recorder) -> None:
        """Add the workers' new intervals and slot samples to an EventRecorder, GPU = rank."""
        for e in self.cluster.fetch_events():
            if e["kind"] == "slots":
                recorder.sample_slots(e["gpu"], e["busy"], e["max_slots"], e["t"])
            else:
                recorder.interval(e["gpu"], e["kind"], e["start"], e["end"])

    def close(self) -> None:
        """Stop the workers."""
        self.cluster.close()


def assign_ranks(homes: list[int | None], world: int) -> list[int]:
    """A rank per rollout with counts equal to within one: each stays on the rank that generated
    it unless that rank is over its share."""
    base, extra = divmod(len(homes), world)
    order = sorted(range(world), key=lambda k: (-homes.count(k), k))
    room = {k: base + (i < extra) for i, k in enumerate(order)}
    out: list[int | None] = []
    for h in homes:
        stays = room.get(h, 0) > 0
        out.append(h if stays else None)
        if stays:
            room[h] -= 1
    spare = iter([k for k in range(world) for _ in range(room[k])])
    return [next(spare) if k is None else k for k in out]


class ClusterTrainer:
    """All trainer ranks as one trainer. The ranks exchange gradients in `finish_step`."""

    def __init__(self, cluster: Cluster, world: int) -> None:
        self.cluster, self.hub, self.world = cluster, cluster.hub, world
        self.version = 0

    def _assign(self, rollouts) -> list[int]:
        return assign_ranks([getattr(r, "rank", None) for r in rollouts], self.world)

    def accumulate(self, rollouts, advantages, weights=None) -> None:
        """Add the gradients of these rollouts, each on the rank it is assigned to."""
        bodies = [([], [], []) for _ in range(self.world)]
        ws = [None] * len(rollouts) if weights is None else weights
        for r, a, w, k in zip(rollouts, advantages, ws, self._assign(rollouts)):
            bodies[k][0].append(r)
            bodies[k][1].append(a)
            bodies[k][2].append(w)
        if weights is None:
            bodies = [b[:2] for b in bodies]
        self.hub.call_all("accumulate", bodies)

    def finish_step(self) -> dict:
        """One optimizer step on every rank. Returns the step's training record."""
        out = self.hub.call_all("finish_step")
        self.version = out[0][1]
        return out[0][0]

    def step(self, rollouts, advantages, weights=None) -> dict:
        """`accumulate`, then `finish_step`."""
        self.accumulate(rollouts, advantages, weights)
        return self.finish_step()

    def logps(self, rollouts) -> list[list[float]]:
        """As `Trainer.logps`: one list per rollout that has tokens, in order."""
        rows = [r for r in rollouts if r.token_ids]
        ranks = self._assign(rows)
        parts = self.hub.call_all(
            "logps", [[r for r, k in zip(rows, ranks) if k == w] for w in range(self.world)])
        streams = [iter(p) for p in parts]
        return [next(streams[k]) for k in ranks]

    def weights(self) -> dict:
        """Empty: each worker copies the weights from its own trainer rank."""
        return {}  # weights stay on the workers; see ClusterEngine.load_weights

    def state_dict(self) -> dict:
        """The trainer state, for a checkpoint."""
        return self.hub.call(0, "state_dict").result()  # every rank holds the same state

    def load_state_dict(self, state: dict) -> None:
        """Load a checkpoint's trainer state on every rank."""
        self.version = self.hub.call_all("load_state_dict", [state] * self.world)[0]

    def set_learning_rate(self, lr: float) -> None:
        """Change the learning rate on every rank."""
        self.hub.call_all("set_learning_rate", [lr] * self.world)

    def save_pretrained(self, path) -> None:
        """Write the final model from rank 0, as `controller._save_final` does."""
        self.hub.call(0, "save_pretrained", str(Path(path).resolve())).result()

    def close(self) -> None:
        """Stop the workers."""
        self.cluster.close()


def skypilot_workers() -> int:
    """One worker per GPU of the SkyPilot task this process runs in."""
    names = ("SKYPILOT_NUM_NODES", "SKYPILOT_NUM_GPUS_PER_NODE")
    if not all(os.environ.get(n) for n in names):
        raise ValueError(f"cluster.launcher skypilot: {' and '.join(names)} are not set. Run "
                         "inside a SkyPilot task, or set cluster.workers")
    nodes, gpus = (int(os.environ[n]) for n in names)
    if nodes * gpus < 1:
        raise ValueError("cluster.launcher skypilot: the task has no GPU; set cluster.workers")
    return nodes * gpus


def default_address() -> str:
    """This machine's address on its default route, for workers that are not on it."""
    try:
        ip = local_ip("192.0.2.1")  # a documentation address: only the default route leads there
    except OSError:
        ip = ""
    if not ip or ip.startswith(("127.", "0.")):
        raise ValueError("no address of this machine found; set cluster.controller_address")
    return ip


def _start(cfg, workers: int | None):
    """(bind address, world size, function that starts the workers given port and token)."""
    c = cfg.cluster
    if c.launcher == "local":
        world = workers or torch.cuda.device_count() or 1

        def start(procs, port, token):
            for i in range(world):
                procs.start(f"worker for gpu {i}", worker_command(f"127.0.0.1:{port}", i), token)

        return "127.0.0.1:0", world, start
    if c.launcher == "ssh":
        hosts = read_hosts(c.hosts_file)
        counts = [gpu_count(h) for h in hosts]
        address = controller_host(hosts)

        def start(procs, port, token):
            for host, n in zip(hosts, counts):
                for i in range(n):
                    argv = ssh_command(host, worker_command(f"{address}:{port}", i))
                    procs.start(f"ssh to {host} for gpu {i}", argv, token, stdin_token=True)

        return f"*:{c.controller_port}", sum(counts), start
    if c.launcher in ("external", "skypilot"):  # another tool starts them
        world = c.workers
        if world is None and c.launcher == "skypilot":
            world = skypilot_workers()
        if not world or world < 1:
            raise ValueError(f"cluster.launcher {c.launcher} needs cluster.workers")
        if not os.environ.get("TURBO_RL_TOKEN"):
            raise ValueError(f"cluster.launcher {c.launcher} needs the run token in "
                             "TURBO_RL_TOKEN")
        return f"*:{c.controller_port}", world, lambda procs, port, token: None
    if c.launcher == "ray":
        from turbo_rl.cluster import ray_launcher

        ray_launcher.check_ray(cfg)
        ray = ray_launcher.import_ray()
        ray.init(address="auto", ignore_reinit_error=True)  # joins the running cluster
        address = c.controller_address or ray.util.get_node_ip_address()

        def start(procs, port, token):
            task = ray.remote(num_gpus=1, max_retries=0)(ray_launcher.run_worker_process)
            for i in range(c.workers):
                ref = task.remote(f"{address}:{port}", os.getcwd(), token)
                procs.add(f"ray task {i}", ray_launcher.RayTask(ref))

        return f"*:{c.controller_port}", c.workers, start
    if c.launcher == "kubernetes":
        from turbo_rl.cluster import kubernetes

        template = kubernetes.check_kubernetes(cfg)
        address = c.controller_address or default_address()

        def start(procs, port, token):
            items = kubernetes.manifests(template, kubernetes.job_name(cfg.run.name), c.workers,
                                         f"{address}:{port}", token)
            job = kubernetes.KubernetesJob(items)
            procs.add(f"kubernetes job {job.name}", job)

        return f"*:{c.controller_port}", c.workers, start
    nodes = subprocess.run(["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]],
                           capture_output=True, text=True, check=True).stdout.split()
    gpus = torch.cuda.device_count()
    address = controller_host(nodes)

    def start(procs, port, token):
        procs.start("srun", srun_command(f"{address}:{port}", len(nodes), gpus), token)

    return f"*:{c.controller_port}", len(nodes) * gpus, start


def make_cluster(cfg, tokenizer=None, workers: int | None = None):
    """(ClusterEngine, ClusterTrainer). `workers` overrides the local GPU count. The tokenizer
    is not used: each worker loads its own."""
    bind, world, start = _start(cfg, workers)
    external = cfg.cluster.launcher in ("external", "skypilot")
    token = os.environ["TURBO_RL_TOKEN"] if external else secrets.token_hex(32)
    procs = Processes()
    hub = Hub(bind, token, world, procs.poll)
    cluster = Cluster(hub, procs, Path(cfg.run.output_dir) / cfg.run.name)
    try:
        start(procs, hub.port, token)
        hub.wait_for_workers(START_TIMEOUT_S)
        first = hub.peers[0].info
        here = first["host"] == socket.gethostname()
        slots = hub.call_all("init", [{
            "cfg": cfg.model_dump(), "rank": k, "world": world,
            "master_addr": None if here else first["ip"],  # None: the controller's address
            "master_port": first["free_port"]} for k in range(world)])
    except BaseException:
        cluster.close()
        raise
    return ClusterEngine(cluster, slots), ClusterTrainer(cluster, world)
