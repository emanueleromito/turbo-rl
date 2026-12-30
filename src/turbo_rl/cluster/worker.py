"""One worker process per GPU: an engine replica, a trainer rank and a reward pool.

The socket thread receives calls; generation runs in the asyncio loop; everything that touches
the trainer runs in one thread, in arrival order, so all ranks enter collectives in the same
order.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from turbo_rl.cluster.transport import TIMEOUT_S, Link, local_ip, split_address

STATUS_PERIOD_S = 0.1
STOP_GRACE_S = 10.0


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _select_gpu(gpu: int) -> None:
    """Show this process one GPU: number `gpu` of those already visible."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = visible.split(",")[gpu] if visible else str(gpu)


def _join_training_job(rank: int, world: int, addr: str, port: int) -> None:
    import torch

    # vLLM's external_launcher reads the same variables.
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK="0",
                      MASTER_ADDR=addr, MASTER_PORT=str(port))
    if sys.platform == "win32":
        os.environ["USE_LIBUV"] = "0"  # Windows builds of torch have no libuv
    if world > 1:
        backend = "cpu:gloo,cuda:nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend, rank=rank, world_size=world)


class EventLog:
    """GPU intervals and slot samples in this worker's clock, written to a local JSONL file."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(path, "w", buffering=1, encoding="utf-8")
        self._new: list = []
        self._lock = threading.Lock()
        self._active, self._since = 0, 0.0

    def _add(self, event: list) -> None:
        self._new.append(event)
        self._file.write(json.dumps(event) + "\n")

    def interval(self, kind: str, start: float) -> None:
        """Record an interval from `start` until now."""
        with self._lock:
            self._add(["interval", kind, start, time.monotonic()])

    def slots(self, busy: int, max_slots: int) -> None:
        """Record how many decode slots are busy."""
        with self._lock:
            self._add(["slots", time.monotonic(), busy, max_slots])

    def generating(self, change: int) -> None:
        """Count of answer groups being decoded went up or down by one."""
        with self._lock:
            self._cut()
            self._active += change

    def _cut(self) -> None:
        now = time.monotonic()
        if self._active:
            self._add(["interval", "generate", self._since, now])
        self._since = now

    def take(self) -> list:
        """Events since the last call; a running generate interval is split here."""
        with self._lock:
            self._cut()
            out, self._new = self._new, []
            return out


class Worker:
    """The worker process: runs the operations the controller asks for."""

    def __init__(self, address: str, gpu: int, token: str, wait_s: float = TIMEOUT_S) -> None:
        self.address, self.gpu, self.token, self.wait_s = address, gpu, token, wait_s
        self.engine = self.trainer = self.pool = None
        self.groups: set[int] = set()

    async def run(self) -> None:
        """Connect to the controller and serve it until the run ends."""
        self.loop, self.stopped = asyncio.get_running_loop(), asyncio.Event()
        self.train_thread = ThreadPoolExecutor(1)
        self.score_thread = ThreadPoolExecutor(1)
        controller = split_address(self.address)[0]
        info = {"host": socket.gethostname(), "ip": local_ip(controller), "gpu": self.gpu,
                "pid": os.getpid(), "free_port": _free_port()}
        self.link = Link(self.address, self.token, info, self._on_call, self._on_lost,
                         self._on_stop, start_timeout_s=self.wait_s)
        while not self.stopped.is_set():
            if self.engine is not None:
                self._send_status()
            try:
                await asyncio.wait_for(self.stopped.wait(), STATUS_PERIOD_S)
            except TimeoutError:
                pass
        if self.pool:
            self.pool.close()
        self.link.close()
        os._exit(0)  # do not wait for threads that may be stuck in a collective

    # -- socket thread -----------------------------------------------------------------------

    def _on_call(self, op, call_id, body) -> None:
        self.loop.call_soon_threadsafe(self._dispatch, op, call_id, body)

    def _on_lost(self, reason: str) -> None:
        # The other threads may be stuck in a collective, so do not wait for them.
        print(f"turbo-rl worker (gpu {self.gpu}): {reason}", file=sys.stderr, flush=True)
        os._exit(1)

    def _on_stop(self) -> None:
        timer = threading.Timer(STOP_GRACE_S, os._exit, [1])
        timer.daemon = True
        timer.start()
        self.loop.call_soon_threadsafe(self.stopped.set)

    # -- event loop --------------------------------------------------------------------------

    def _dispatch(self, op, call_id, body) -> None:
        if op == "generate":
            task = self.loop.create_task(self._generate(*body))
        elif op == "cancel":
            self.loop.call_soon(self._cancel, body)  # after the first step of its generate
            return
        elif op == "events":  # not in the trainer thread: it may be stuck in a collective
            task = self.loop.run_in_executor(None, self.log.take)
        else:
            task = self.loop.run_in_executor(self.train_thread, getattr(self, f"op_{op}"), body)
        task.add_done_callback(lambda t: self._reply(call_id, t))

    def _reply(self, call_id: int, task) -> None:
        if task.cancelled():
            return
        if e := task.exception():
            self.link.send("error", call_id, "".join(traceback.format_exception(e)))
        else:
            self.link.send("result", call_id, task.result())

    def _send_status(self) -> None:
        busy = self.engine.busy_slots()
        self.log.slots(busy, self.engine.max_slots)
        self.link.send("status", 0, {
            "busy": busy, "timeouts": self.pool.timeouts, "errors": self.pool.errors,
            "progress": {g: self.engine.progress(g) for g in self.groups}})

    async def _generate(self, problem, n, group_id, seed, greedy, max_new_tokens) -> list:
        from turbo_rl.rewards.pool import score_group

        self.groups.add(group_id)
        self.log.generating(+1)
        try:
            rollouts = await self.engine.generate(problem, n, group_id, seed, greedy,
                                                  max_new_tokens)
        finally:
            self.log.generating(-1)
            self.groups.discard(group_id)
        if not greedy:  # evaluation answers are scored by the controller with the raw checker
            await self.loop.run_in_executor(self.score_thread, score_group, self.pool,
                                            self.guards, rollouts)
        return rollouts

    def _cancel(self, group_id: int) -> None:
        if group_id in self.groups:
            self.engine.cancel(group_id)

    # -- trainer thread ----------------------------------------------------------------------

    def op_init(self, body: dict) -> int:
        """Build the engine, the trainer rank and the reward pool."""
        from turbo_rl.config import Config
        from turbo_rl.controller import load_tokenizer, make_engine, make_source
        from turbo_rl.rewards.guards import make_guards
        from turbo_rl.rewards.pool import RewardPool
        from turbo_rl.trainer.ddp import Trainer

        cfg = Config.model_validate(body["cfg"])
        rank, world = body["rank"], body["world"]
        _join_training_job(rank, world, body["master_addr"] or split_address(self.address)[0],
                           body["master_port"])
        run_dir = Path(cfg.run.output_dir) / cfg.run.name
        self.log = EventLog(run_dir / f"worker_{rank}.jsonl")
        tokenizer = load_tokenizer(cfg)
        self.trainer = Trainer(cfg, tokenizer)
        self.guards = make_guards(cfg.rewards, cfg.rollout.max_new_tokens)
        self.pool = RewardPool(make_source(cfg), cfg.rewards.timeout_seconds,
                               "answer_tag" in cfg.rewards.guards)
        share = cfg.model_copy(deep=True)  # slots for this engine's share of the step
        share.rollout.prompts_per_step = math.ceil(cfg.rollout.prompts_per_step / world)
        self.engine = make_engine(share, tokenizer)
        return self.engine.max_slots

    def op_accumulate(self, body) -> None:
        """`Trainer.accumulate` on this rank."""
        start = time.monotonic()
        self.trainer.accumulate(*body)
        self.log.interval("train", start)

    def op_finish_step(self, _) -> tuple[dict, int]:
        """`Trainer.finish_step` on this rank."""
        start = time.monotonic()
        stats = self.trainer.finish_step()
        self.log.interval("train", start)
        return stats, self.trainer.version

    def op_logps(self, rollouts) -> list:
        """`Trainer.logps` on this rank."""
        return self.trainer.logps(rollouts)

    def op_load_weights(self, version: int) -> None:
        """Copy the trainer's weights into the engine on the same GPU."""
        start = time.monotonic()
        self.engine.load_weights(version, self.trainer.weights())
        self.log.interval("sync", start)

    def op_unload_version(self, version: int) -> None:
        """Unload a weight version from the engine."""
        self.engine.unload_version(version)

    def op_state_dict(self, _) -> dict:
        """The trainer state, for a checkpoint."""
        return self.trainer.state_dict()

    def op_load_state_dict(self, state: dict) -> int:
        """Load a checkpoint's trainer state."""
        self.trainer.load_state_dict(state)
        return self.trainer.version

    def op_set_learning_rate(self, lr: float) -> None:
        """Change the learning rate."""
        self.trainer.set_learning_rate(lr)

    def op_save_pretrained(self, path: str) -> None:
        """Write the final model."""
        from turbo_rl.controller import _save_final

        _save_final(self.trainer, Path(path))


_NO_TOKEN = "TURBO_RL_TOKEN is not set: it must hold the controller's run token"


def run_worker(address: str, gpu: int, wait_s: float = TIMEOUT_S) -> None:
    """Run one worker until the controller stops it. This is what `turbo-rl worker` calls.
    `wait_s` is how long to wait for the controller's first message."""
    token = os.environ.pop("TURBO_RL_TOKEN", None)
    if not token:
        raise RuntimeError(_NO_TOKEN)
    _select_gpu(gpu)
    asyncio.run(Worker(address, gpu, token, wait_s).run())


def run_all_workers(address: str, wait_s: float = TIMEOUT_S) -> int:
    """Run one worker process per visible GPU (at least one) and wait for them. This is what
    `turbo-rl worker --gpu all` calls. Returns 0 when all ended with 0; when one fails, stops the
    others and returns its exit code. This process loads no model and creates no CUDA context."""
    import torch

    from turbo_rl.cluster import launcher

    if not os.environ.get("TURBO_RL_TOKEN"):  # the children inherit it
        raise RuntimeError(_NO_TOKEN)

    def terminated(signum, frame) -> None:  # without this, SIGTERM leaves the children running
        sys.exit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminated)
    procs: list[subprocess.Popen] = []
    try:
        for gpu in range(torch.cuda.device_count() or 1):
            argv = launcher.worker_command(address, gpu, wait_s)
            procs.append(subprocess.Popen(argv, stdin=subprocess.DEVNULL))
        while True:
            codes = [p.poll() for p in procs]
            for gpu, code in enumerate(codes):
                if code:
                    print(f"turbo-rl worker: the worker for gpu {gpu} exited with code {code}; "
                          "stopping the others", file=sys.stderr, flush=True)
                    return code if code > 0 else 128 - code  # negative: ended by a signal
            if None not in codes:
                return 0
            time.sleep(STATUS_PERIOD_S)
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(STOP_GRACE_S)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        signal.signal(signal.SIGTERM, previous)
