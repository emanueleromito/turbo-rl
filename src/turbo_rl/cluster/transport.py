"""Controller-worker messages over ZeroMQ, the same for local and remote workers.

A message is `[op, call_id, body]`, encoded with msgpack; tensors travel as raw buffers in extra
frames. Nothing is unpickled. A worker registers with the run's secret token, the controller
gives it a rank, and only registered workers are listened to. Both ends send a heartbeat every
second from the socket thread, so a long training step does not look like a lost peer.
"""

from __future__ import annotations

import hmac
import queue
import socket
import threading
import time
from concurrent.futures import FIRST_EXCEPTION, Future, wait
from dataclasses import dataclass, field, fields
from importlib import metadata

import msgpack
import torch
import zmq

from turbo_rl.engine.base import Rollout
from turbo_rl.tasks.base import Problem

HEARTBEAT_S = 1.0
TIMEOUT_S = 30.0
CLOCK_PINGS = 8
_POLL_MS = 200
_TENSOR, _TUPLE, _PROBLEM, _ROLLOUT = 1, 2, 3, 4
_DATACLASSES = {Problem: _PROBLEM, Rollout: _ROLLOUT}


class WorkerLost(RuntimeError):
    """A worker exited or went silent. The controller may restart the run from a checkpoint."""


def pack(obj) -> list[bytes]:
    """msgpack header, then one raw buffer per tensor."""
    frames: list[bytes] = [b""]

    def default(x):
        if isinstance(x, torch.Tensor):
            t = x.detach().cpu().contiguous()
            raw = t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""
            frames.append(raw)
            spec = [str(t.dtype).removeprefix("torch."), list(t.shape), len(frames) - 1]
            return msgpack.ExtType(_TENSOR, encode(spec))
        if type(x) is tuple:
            return msgpack.ExtType(_TUPLE, encode(list(x)))
        if type(x) in _DATACLASSES:
            values = [getattr(x, f.name) for f in fields(x)]
            return msgpack.ExtType(_DATACLASSES[type(x)], encode(values))
        raise TypeError(f"cannot send a {type(x).__name__}")

    def encode(x) -> bytes:
        return msgpack.packb(x, default=default, strict_types=True)

    frames[0] = encode(obj)
    return frames


def unpack(frames: list[bytes]):
    """The inverse of `pack`."""
    def ext(code, data):
        value = decode(data)
        if code == _TUPLE:
            return tuple(value)
        if code == _PROBLEM:
            return Problem(*value)
        if code == _ROLLOUT:
            return Rollout(*value)
        if code == _TENSOR:
            name, shape, i = value
            dtype = getattr(torch, name)
            if not isinstance(dtype, torch.dtype):
                raise ValueError(f"bad tensor dtype {name!r}")
            if not frames[i]:
                return torch.empty(shape, dtype=dtype)
            return torch.frombuffer(bytearray(frames[i]), dtype=dtype).reshape(shape)
        raise ValueError(f"unknown message type {code}")

    def decode(data):
        return msgpack.unpackb(data, ext_hook=ext, strict_map_key=False)

    return decode(frames[0])


def package_version() -> str:
    """The installed turbo-rl version, compared between controller and workers."""
    return metadata.version("turbo-rl")


def split_address(address: str) -> tuple[str, int]:
    """`host:port` as (host, port)."""
    host, _, port = address.rpartition(":")
    if not host or not port.isdigit():
        raise ValueError(f"expected <host:port>, got {address!r}")
    return host, int(port)


def local_ip(toward: str) -> str:
    """This machine's address on the route to `toward` (no packet is sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect((toward, 9))
        return s.getsockname()[0]


class _SocketThread:
    """Owns one ZeroMQ socket in one thread; `_post` may be called from any thread."""

    def __init__(self, kind: int) -> None:
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(kind)
        self._sock.setsockopt(zmq.LINGER, 1000)
        self._sock.setsockopt(zmq.SNDHWM, 0)  # no limit: a full ROUTER queue drops messages
        self._sock.setsockopt(zmq.RCVHWM, 0)
        self._out: queue.SimpleQueue = queue.SimpleQueue()
        self._wake_r, self._wake_w = socket.socketpair()
        self._wake_r.setblocking(False)
        self._wake_w.setblocking(False)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _post(self, frames: list[bytes]) -> None:
        self._out.put(frames)
        self._wake()

    def _wake(self) -> None:
        try:
            self._wake_w.send(b"x")
        except OSError:
            pass  # buffer full: the thread is already awake; or closed: nobody to send to

    def _run(self) -> None:
        try:
            self._loop()
        except Exception as e:  # never leave callers waiting on a dead thread
            self._broken(f"transport error ({type(e).__name__}: {e})")
        finally:
            self._sock.close()
            self._ctx.term()
            self._wake_r.close()
            self._wake_w.close()

    def _loop(self) -> None:
        poller = zmq.Poller()
        poller.register(self._sock, zmq.POLLIN)
        poller.register(self._wake_r, zmq.POLLIN)
        last_beat = 0.0
        while True:
            stopping = self._stop.is_set()
            ready = dict(poller.poll(0 if stopping else _POLL_MS))
            if self._wake_r.fileno() in ready:
                self._wake_r.recv(65536)
            while not self._out.empty():
                self._sock.send_multipart(self._out.get())
            if stopping:
                break
            while self._sock in ready:
                try:
                    frames = self._sock.recv_multipart(zmq.NOBLOCK)
                except zmq.Again:
                    break
                self._receive(frames)
            now = time.monotonic()
            if now - last_beat >= HEARTBEAT_S:
                last_beat = now
                self._beat()
            self._check()

    def _close_socket(self) -> None:
        self._stop.set()
        self._wake()
        self._thread.join(5)


@dataclass
class Peer:
    """One connected worker, as the controller sees it."""

    identity: bytes
    info: dict  # host, ip, gpu, pid, free_port
    rank: int = -1
    last_seen: float = 0.0
    status: dict = field(default_factory=dict)  # last `status` body
    clocks: list = field(default_factory=list)  # (round trip, worker clock - controller clock)

    @property
    def name(self) -> str:
        """The worker's name in error messages."""
        where = f"{self.info['host']} gpu {self.info['gpu']}"
        return f"worker {self.rank} ({where})" if self.rank >= 0 else f"worker on {where}"

    @property
    def clock_offset(self) -> float:
        """Worker clock minus controller clock, from the ping with the shortest round trip."""
        return min(self.clocks)[1]


class Hub(_SocketThread):
    """Controller end. `poll_processes()` returns a message when a started process has exited."""

    def __init__(self, bind: str, token: str, world: int, poll_processes=lambda: None,
                 timeout_s: float = TIMEOUT_S) -> None:
        super().__init__(zmq.ROUTER)
        host, port = split_address(bind)
        if port:
            self._sock.bind(f"tcp://{host}:{port}")
            self.port = port
        else:
            self.port = self._sock.bind_to_random_port(f"tcp://{host}")
        self.token, self.world, self.timeout_s = token, world, timeout_s
        self.poll_processes = poll_processes
        self.error: str | None = None
        self.lost = False  # the error is a lost worker: a restart may help
        self.peers: list[Peer] = []  # in rank order once `wait_for_workers` returns
        self._by_id: dict[bytes, Peer] = {}
        self._calls: dict[int, tuple[Peer, Future]] = {}
        self._next = 0
        self._lock = threading.Lock()
        self._changed = threading.Condition(self._lock)
        self._closing = False
        self._thread.start()

    # -- calls -------------------------------------------------------------------------------

    def _exception(self) -> RuntimeError:
        return (WorkerLost if self.lost else RuntimeError)(self.error)

    def check(self) -> None:
        """Raise if a worker was lost or failed."""
        if self.error:
            raise self._exception()

    def wait_lost(self, timeout_s: float) -> bool:
        """Whether a worker is lost, waiting up to `timeout_s` for the hub to notice: a rank's
        error can arrive before the hub sees that its peer exited."""
        with self._changed:
            self._changed.wait_for(lambda: self.error, timeout_s)
            return self.lost

    def call(self, rank: int, op: str, body=None) -> Future:
        """Call an operation on one worker. Returns a future with its reply."""
        peer, future = self.peers[rank], Future()
        future.set_running_or_notify_cancel()  # a cancelled waiter must not cancel it
        with self._lock:
            self.check()
            self._next += 1
            call_id = self._next
            self._calls[call_id] = (peer, future)
        self._send(peer, op, call_id, body)
        return future

    def call_all(self, op: str, bodies=None) -> list:
        """Run `op` on every rank and wait; the first error is raised without waiting for the
        others, which may be stuck in a collective."""
        futures = [self.call(k, op, bodies[k] if bodies else None) for k in range(self.world)]
        for f in wait(futures, return_when=FIRST_EXCEPTION).done:
            f.result()
        return [f.result() for f in futures]

    def notify(self, rank: int, op: str, body=None) -> None:
        """Send an operation to one worker without waiting for a reply."""
        self._send(self.peers[rank], op, 0, body)

    def _send(self, peer: Peer, op: str, call_id: int, body) -> None:
        self._post([peer.identity, *pack([op, call_id, body])])

    # -- start and stop ----------------------------------------------------------------------

    def wait_for_workers(self, timeout_s: float) -> None:
        """Wait for `world` registrations and clock measurements, then give out ranks: this
        machine's workers first, then by host and GPU index."""
        def ready():
            return self.error or (len(self._by_id) == self.world
                                  and all(len(p.clocks) >= CLOCK_PINGS
                                          for p in self._by_id.values()))

        with self._changed:
            if not self._changed.wait_for(ready, timeout_s):
                raise RuntimeError(f"only {len(self._by_id)} of {self.world} workers registered "
                                   f"within {timeout_s:.0f} s")
            self.check()
            here = socket.gethostname()
            self.peers = sorted(self._by_id.values(), key=lambda p: (
                p.info["host"] != here, p.info["host"], p.info["gpu"]))
            for k, p in enumerate(self.peers):
                p.rank = k

    def close(self) -> None:
        """Tell the workers to stop and close the socket."""
        self._closing = True
        for p in list(self._by_id.values()):
            self._send(p, "stop", 0, None)
        self._close_socket()
        self._fail("the cluster is closed")

    # -- socket thread -----------------------------------------------------------------------

    def _receive(self, frames: list[bytes]) -> None:
        identity, peer = frames[0], self._by_id.get(frames[0])
        try:
            op, call_id, body = unpack(frames[1:])
        except Exception as e:
            if peer:
                self._fail(f"{peer.name} sent an unreadable message ({type(e).__name__}: {e})")
            return
        if peer is None:
            if op == "register":
                self._register(identity, body)
            return
        peer.last_seen = time.monotonic()
        if op == "status":
            peer.status = body
        elif op == "pong":
            sent, clock = body
            now = time.monotonic()
            peer.clocks.append((now - sent, clock - (sent + now) / 2))
            if len(peer.clocks) < CLOCK_PINGS:
                self._send(peer, "ping", 0, now)
            else:
                with self._changed:
                    self._changed.notify_all()
        elif op in ("result", "error"):
            with self._lock:
                _, future = self._calls.pop(call_id, (None, None))
            if future is None:
                return
            if op == "result":
                future.set_result(body)
            else:
                future.set_exception(RuntimeError(f"{peer.name} failed:\n{body}"))

    def _register(self, identity: bytes, body) -> None:
        body = body if isinstance(body, dict) else {}
        reason = None
        if not hmac.compare_digest(str(body.get("token")).encode(), self.token.encode()):
            reason = "bad token"
        elif body.get("version") != package_version():
            reason = f"turbo-rl {body.get('version')}, the controller has {package_version()}"
        elif len(self._by_id) == self.world:
            reason = f"all {self.world} ranks are taken"
        if reason:
            self._post([identity, *pack(["reject", 0, reason])])
            return
        peer = Peer(identity, body["info"], last_seen=time.monotonic())
        self._by_id[identity] = peer
        self._send(peer, "ping", 0, time.monotonic())

    def _beat(self) -> None:
        for p in list(self._by_id.values()):
            self._send(p, "heartbeat", 0, None)

    def _check(self) -> None:
        if self._closing or self.error:
            return
        exited = self.poll_processes()
        if exited:
            self._fail(f"lost a worker: {exited}; the run is stopped", lost=True)
            return
        now = time.monotonic()
        for p in list(self._by_id.values()):
            if now - p.last_seen > self.timeout_s:
                self._fail(f"lost {p.name}: no message for {self.timeout_s:.0f} s; "
                           "the run is stopped", lost=True)
                return

    def _broken(self, message: str) -> None:
        self._fail(message)

    def _fail(self, message: str, lost: bool = False) -> None:
        with self._changed:
            if not self.error:
                self.error, self.lost = message, lost
            calls, self._calls = list(self._calls.values()), {}
            self._changed.notify_all()
        for _, future in calls:
            future.set_exception(self._exception())


class Link(_SocketThread):
    """Worker end. `on_call(op, call_id, body)`, `on_lost(reason)` and `on_stop()` run in the
    socket thread and must not block. The controller's first message may take `start_timeout_s`
    (default: `timeout_s`); after it, `timeout_s` applies."""

    def __init__(self, address: str, token: str, info: dict, on_call, on_lost, on_stop,
                 timeout_s: float = TIMEOUT_S, start_timeout_s: float | None = None) -> None:
        super().__init__(zmq.DEALER)
        host, port = split_address(address)
        self._sock.connect(f"tcp://{host}:{port}")
        self.on_call, self.on_lost, self.on_stop = on_call, on_lost, on_stop
        self.timeout_s = timeout_s
        self._limit_s = timeout_s if start_timeout_s is None else start_timeout_s
        self._last_seen = time.monotonic()
        self.send("register", 0, {"token": token, "version": package_version(), "info": info})
        self._thread.start()

    def send(self, op: str, call_id: int, body) -> None:
        """Send a message to the controller."""
        self._post(pack([op, call_id, body]))

    def close(self) -> None:
        """Close the connection."""
        self._close_socket()

    def _receive(self, frames: list[bytes]) -> None:
        op, call_id, body = unpack(frames)
        self._last_seen = time.monotonic()
        self._limit_s = self.timeout_s
        if op == "ping":
            self.send("pong", 0, [body, time.monotonic()])
        elif op == "reject":
            self.on_lost(f"the controller rejected this worker: {body}")
        elif op == "stop":
            self.on_stop()
        elif op != "heartbeat":
            self.on_call(op, call_id, body)

    def _broken(self, message: str) -> None:
        self.on_lost(message)

    def _beat(self) -> None:
        self.send("heartbeat", 0, None)

    def _check(self) -> None:
        if time.monotonic() - self._last_seen > self._limit_s:
            self.on_lost(f"no message from the controller for {self._limit_s:.0f} s")
