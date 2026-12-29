"""Summary writers. Metric definitions: docs/reference/metrics.md."""

from __future__ import annotations

import json
from importlib import metadata
from pathlib import Path

BUSY_THRESHOLD_PCT = 50.0
_PACKAGES = ("turbo-rl", "torch", "transformers", "peft", "vllm", "trl", "pynvml", "pydantic")


def package_versions() -> dict[str, str | None]:
    """Installed versions of the packages that matter for a run. None if not installed."""
    out = {}
    for p in _PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def _percentile(sorted_vals: list[float], q: float) -> float:
    k = (len(sorted_vals) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def nvml_summary(samples: list[dict], threshold: float = BUSY_THRESHOLD_PCT) -> dict:
    """Aggregate NVML samples. Every field is NVML-derived, not the generate/train/sync split."""
    if not samples:
        return {"nvml_samples": 0}
    util = sorted(s["util_pct"] for s in samples)
    n = len(util)
    gpus = sorted({s["gpu"] for s in samples})
    return {
        "nvml_samples": n,
        "nvml_gpus": len(gpus),
        "nvml_util_mean_pct": sum(util) / n,
        "nvml_util_p50_pct": _percentile(util, 0.50),
        "nvml_util_p90_pct": _percentile(util, 0.90),
        "nvml_util_p99_pct": _percentile(util, 0.99),
        "nvml_busy_threshold_pct": threshold,
        "nvml_approx_busy_share": sum(u >= threshold for u in util) / n,
        "nvml_approx_idle_share": sum(u < threshold for u in util) / n,
        "nvml_peak_mem_mb": max(s["mem_used_mb"] for s in samples),
    }


def profile_summary(
    command: list[str],
    exit_code: int,
    wall_clock_s: float,
    samples: list[dict],
    nvml_unavailable: str | None = None,
) -> dict:
    """The `summary.json` of `turbo-rl profile`."""
    nv = nvml_summary(samples)
    gpus = nv.get("nvml_gpus")
    return {
        "source": "nvml_only",
        "note": (
            "Wrapped external command: the only data source is NVML. Busy/idle shares are "
            "approximate (utilisation above/below a threshold) and are not the "
            "generate/train/sync split."
        ),
        "command": command,
        "exit_code": exit_code,
        "wall_clock_s": wall_clock_s,
        "gpu_hours": gpus * wall_clock_s / 3600 if gpus else None,
        "nvml_unavailable": nvml_unavailable,
        **nv,
        "package_versions": package_versions(),
    }


def write_json(path: str | Path, data: dict) -> None:
    """Write `data` as indented JSON, creating the directory if needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def flops_per_token(n_params: int, lora: bool) -> int:
    """Model FLOPs per trained token: 2N to generate it, then 6N to train on it, or 4N under LoRA
    (no weight gradients for the frozen base). Attention, recomputation and the extra forward
    passes (old log-probabilities, the agreement check) are left out, so this is a lower bound."""
    return (2 + (4 if lora else 6)) * n_params


def run_summary(step_metrics: list[dict], n_gpus: int, wall_clock_s: float,
                n_params: int | None = None, lora: bool = False,
                peak_tflops: float | None = None) -> dict:
    """Summary for a turbo-rl run, from EventRecorder.step_metrics(). GPU-hours include start-up.
    Tokens are those of the trained answers; answers cut or dropped by the scheduler don't count.
    `peak_tflops`: one GPU's dense peak for the run's dtype, from its datasheet, for the MFU."""
    n = len(step_metrics)
    total_time = sum(m["step_time_s"] for m in step_metrics)
    totals = {k: 0.0 for k in ("generate", "train", "sync", "idle")}
    for m in step_metrics:
        for shares in m["shares_pct"].values():
            for k, v in shares.items():
                totals[k] += v * m["step_time_s"]
    denom = total_time * max(len(step_metrics[0]["shares_pct"]), 1) if n else 0
    fills = [m["slot_fill"] for m in step_metrics if m["slot_fill"] is not None]
    bubbles = [m["bubble_ratio"] for m in step_metrics if m["bubble_ratio"] is not None]
    tok_s = sum(m["tokens"] for m in step_metrics) / total_time if total_time else None
    per_gpu = tok_s / n_gpus if tok_s is not None and n_gpus else None
    tflops = per_gpu * flops_per_token(n_params, lora) / 1e12 if per_gpu and n_params else None
    return {
        "source": "turbo_rl",
        "steps": n,
        "wall_clock_s": wall_clock_s,
        "gpu_hours": n_gpus * wall_clock_s / 3600,
        "step_time_mean_s": total_time / n if n else None,
        "gpu_time_split_pct": {k: v / denom for k, v in totals.items()} if denom else None,
        "slot_fill_mean": sum(fills) / len(fills) if fills else None,
        "bubble_ratio_mean": sum(bubbles) / len(bubbles) if bubbles else None,
        "tokens_per_s": tok_s,
        "tokens_per_s_per_gpu": per_gpu,
        "model_params": n_params,
        "model_tflops_per_s_per_gpu": tflops,
        "mfu": tflops / peak_tflops if tflops is not None and peak_tflops else None,
        "package_versions": package_versions(),
    }
