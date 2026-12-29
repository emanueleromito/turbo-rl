"""Event recorder: GPU intervals (generate / train / sync), engine slot samples, token counts.

Per step and per GPU the four shares generate / train / sync / idle sum to 100%. Where
intervals overlap (tail-fill training while the engine still decodes), each instant is
counted once, with priority sync > train > generate.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

KINDS = ("generate", "train", "sync")
_PRIORITY = ("sync", "train", "generate")


@dataclass
class _Interval:
    gpu: int
    kind: str
    start: float
    end: float


@dataclass
class _Slot:
    gpu: int
    t: float
    busy: int
    max_slots: int


@dataclass
class EventRecorder:
    """Collects what the GPUs did, and turns it into per-step figures."""

    clock: callable = time.monotonic
    intervals: list[_Interval] = field(default_factory=list)
    slots: list[_Slot] = field(default_factory=list)
    tokens: list[tuple[float, int]] = field(default_factory=list)
    steps: dict[int, list[float]] = field(default_factory=dict)  # step -> [start, end]
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def begin_step(self, step: int, t: float | None = None) -> None:
        """Mark the start of a step."""
        with self._lock:
            self.steps[step] = [self.clock() if t is None else t, float("nan")]

    def end_step(self, step: int, t: float | None = None) -> None:
        """Mark the end of a step."""
        with self._lock:
            self.steps[step][1] = self.clock() if t is None else t

    def interval(self, gpu: int, kind: str, start: float, end: float) -> None:
        """Record that a GPU was generating, training or syncing from `start` to `end`."""
        if kind not in KINDS:
            raise ValueError(f"unknown interval kind {kind!r}")
        with self._lock:
            self.intervals.append(_Interval(gpu, kind, start, end))

    @contextmanager
    def span(self, gpu: int, kind: str):
        """Record the time spent inside a `with` block as an interval."""
        start = self.clock()
        try:
            yield
        finally:
            self.interval(gpu, kind, start, self.clock())

    def sample_slots(self, gpu: int, busy: int, max_slots: int, t: float | None = None) -> None:
        """Record how many decode slots are busy."""
        with self._lock:
            self.slots.append(_Slot(gpu, self.clock() if t is None else t, busy, max_slots))

    def add_tokens(self, n: int, t: float | None = None) -> None:
        """Count generated tokens."""
        with self._lock:
            self.tokens.append((self.clock() if t is None else t, n))

    def gpus(self) -> list[int]:
        """Every GPU seen so far."""
        return sorted({i.gpu for i in self.intervals} | {s.gpu for s in self.slots})

    def step_metrics(self) -> list[dict]:
        """One dict per step: time split, slot fill, bubble ratio, tokens per second."""
        out = []
        gpus = self.gpus()
        for step, (t0, t1) in sorted(self.steps.items()):
            dur = t1 - t0
            if not dur > 0:
                continue
            per_gpu = {g: self._shares(g, t0, t1) for g in gpus}
            engines = {s.gpu for s in self.slots if t0 <= s.t <= t1}
            busy_total = sum(self._busy_time(g, t0, t1) for g in engines)
            tokens = sum(n for t, n in self.tokens if t0 <= t <= t1)
            out.append(
                {
                    "step": step,
                    "step_time_s": dur,
                    "shares_pct": per_gpu,
                    "slot_fill": self._slot_fill(t0, t1),
                    "bubble_ratio": (1 - busy_total / (len(engines) * dur)) if engines else None,
                    "tokens": tokens,
                    "tokens_per_s": tokens / dur,
                }
            )
        return out

    def _shares(self, gpu: int, t0: float, t1: float) -> dict[str, float]:
        ivs = [
            (max(i.start, t0), min(i.end, t1), i.kind)
            for i in self.intervals
            if i.gpu == gpu and i.end > t0 and i.start < t1
        ]
        cuts = sorted({t0, t1, *[x for a, b, _ in ivs for x in (a, b)]})
        secs = dict.fromkeys(KINDS, 0.0)
        for a, b in zip(cuts, cuts[1:]):
            active = {k for s, e, k in ivs if s <= a and e >= b}
            for k in _PRIORITY:
                if k in active:
                    secs[k] += b - a
                    break
        total = t1 - t0
        secs["idle"] = max(total - sum(secs.values()), 0.0)
        norm = sum(secs.values())
        return {k: 100.0 * v / norm for k, v in secs.items()}

    def _busy_time(self, gpu: int, t0: float, t1: float) -> float:
        pts = sorted((s.t, s.busy) for s in self.slots if s.gpu == gpu and t0 <= s.t <= t1)
        busy = 0.0
        for (t, b), nxt in zip(pts, [p[0] for p in pts[1:]] + [t1]):
            if b > 0:
                busy += nxt - t
        return busy

    def _slot_fill(self, t0: float, t1: float) -> float | None:
        gen = {}
        for i in self.intervals:
            if i.kind == "generate":
                gen.setdefault(i.gpu, []).append((i.start, i.end))
        vals = [
            s.busy / s.max_slots
            for s in self.slots
            if t0 <= s.t <= t1 and any(a <= s.t <= b for a, b in gen.get(s.gpu, []))
        ]
        return sum(vals) / len(vals) if vals else None
