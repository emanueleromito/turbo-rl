"""Background NVML sampler (20 Hz by default) writing one JSON line per sample per GPU."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path

Sample = dict  # {"gpu": int, "util_pct": float, "mem_used_mb": float, "mem_total_mb": float}


def pynvml_sampler() -> Callable[[], list[Sample]]:
    """Return a callable that reads every GPU. Raises RuntimeError if NVML is unavailable."""
    try:
        import pynvml

        pynvml.nvmlInit()
        n = pynvml.nvmlDeviceGetCount()
        handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(n)]
    except Exception as e:  # no driver, no GPU, missing library
        raise RuntimeError(f"NVML unavailable ({type(e).__name__}: {e})") from e

    def read() -> list[Sample]:
        out = []
        for i, h in enumerate(handles):
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            out.append(
                {
                    "gpu": i,
                    "util_pct": float(util.gpu),
                    "mem_used_mb": mem.used / 2**20,
                    "mem_total_mb": mem.total / 2**20,
                }
            )
        return out

    return read


class NvmlSampler:
    """Samples every GPU in a background thread and writes `gpu.jsonl`."""

    def __init__(
        self,
        path: str | Path,
        sampler: Callable[[], list[Sample]] | None = None,
        hz: float = 20.0,
    ):
        self.path = Path(path)
        self.period = 1.0 / hz
        self.unavailable: str | None = None
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        try:
            self._read = sampler if sampler is not None else pynvml_sampler()
        except RuntimeError as e:
            self._read = None
            self.unavailable = f"{e}; GPU metrics will be empty"

    def start(self, elapsed: float = 0.0) -> None:
        """`elapsed` > 0 goes on with the file of a resumed run, from that time on."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        if elapsed and self.path.exists():
            lines = self.path.read_text(encoding="utf-8").splitlines(keepends=True)
            lines = [x for x in lines if x.endswith("\n") and json.loads(x)["t"] <= elapsed]
        self.path.write_text("".join(lines), encoding="utf-8")
        self.samples = [json.loads(x) for x in lines]
        if self._read is None:
            return
        self._t0 = time.monotonic() - elapsed
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> list[dict]:
        """Stop sampling and return every sample."""
        self._stop.set()
        if self._thread:
            self._thread.join()
        return self.samples

    def _run(self) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            while not self._stop.is_set():
                tick = time.monotonic()
                try:
                    readings = self._read()
                except Exception as e:
                    self.unavailable = f"NVML read failed ({type(e).__name__}: {e})"
                    return
                for r in readings:
                    rec = {"t": tick - self._t0, **r}
                    self.samples.append(rec)
                    f.write(json.dumps(rec) + "\n")
                f.flush()
                self._stop.wait(max(self.period - (time.monotonic() - tick), 0))
