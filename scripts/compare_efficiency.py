"""GPU efficiency of finished runs, turbo-rl or TRL, side by side, from their logs only.

    python scripts/compare_efficiency.py RUN_DIR [RUN_DIR ...] [--usd-per-gpu-hour 3.20]

A run dir is one under the `turbo-rl-runs` volume: a turbo-rl run (`steps.jsonl`, `gpu.jsonl`,
`config.yaml`) or a TRL run wrapped by `turbo-rl profile` (`gpu.jsonl`, `train/step_times.jsonl`,
`train/log_history.json`, and the config next to it is read from `--trl-config`). A TRL run's
side is `trl-<baseline>` from `train/baseline.json` (`trl` for runs from before that file).

Per run:
- step time: mean and median of the steps (step 1 includes warm-up, so the median is shown too);
- GPU-seconds per step: GPUs x step time;
- answer tokens per GPU-second: completion tokens of the step's batch (mean answer length x
  answers per step) / GPU-seconds. turbo-rl generates some answers it throws away (cancelled,
  over-requested); those are not counted, so both sides count the same useful work. The async
  TRL baseline packs rows by tokens, so its answers per step are read from the log
  (`batch/samples_per_step`), not from the config;
- NVML utilisation, mean and share of samples at or above 50%, over the training window only
  (the last sum-of-step-times seconds of the samples, so start-up and model loading are left out);
  per GPU and overall. NVML utilisation is "a kernel was running", not useful work;
- cost per step: GPU-seconds x price per GPU-hour / 3600 (price includes CPU and memory share).

Prints a table and a JSON line, and the SHA-256 of that JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

BUSY_PCT = 50.0


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _answers_per_step(cfg: dict) -> int:
    r = cfg["rollout"]
    return int(r["prompts_per_step"]) * int(r["group_size"])


def _load(run: Path, trl_config: Path | None) -> dict:
    import yaml

    if (run / "steps.jsonl").exists():
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        steps = [s for s in _jsonl(run / "steps.jsonl") if not s.get("skipped_step")]
        times = [s["step_time_s"] for s in steps]
        lengths = [s["completion_tokens_mean"] for s in steps]
        side = "turbo-rl"
    else:
        if trl_config is None:
            raise SystemExit(f"{run} is a TRL run: pass --trl-config")
        cfg = yaml.safe_load(trl_config.read_text(encoding="utf-8"))
        times = [s["step_time_s"] for s in _jsonl(run / "train" / "step_times.jsonl")]
        hist = json.loads((run / "train" / "log_history.json").read_text(encoding="utf-8"))
        lengths = [h["completions/mean_length"] for h in hist if "completions/mean_length" in h]
        marker = run / "train" / "baseline.json"
        side = "trl"
        if marker.exists():
            side += "-" + json.loads(marker.read_text(encoding="utf-8"))["baseline"]
        per_step = [h["batch/samples_per_step"] for h in hist if "batch/samples_per_step" in h]
    n = min(len(times), len(lengths))
    if not n:
        raise SystemExit(f"{run}: no finished steps")
    times, lengths = times[:n], lengths[:n]
    answers = [_answers_per_step(cfg)] * n
    if side != "turbo-rl" and per_step:
        if len(per_step) < n:
            raise SystemExit(f"{run}: batch/samples_per_step logged for {len(per_step)} of "
                             f"{n} steps")
        answers = per_step[:n]
    samples = _jsonl(run / "gpu.jsonl")
    return {"side": side, "times": times, "lengths": lengths, "samples": samples,
            "answers": answers}


def summarise(run: Path, usd_per_gpu_hour: float, trl_config: Path | None = None) -> dict:
    d = _load(run, trl_config)
    samples = d["samples"]
    gpus = sorted({s["gpu"] for s in samples}) or [0]
    n_gpus = len(gpus)
    train_s = sum(d["times"])
    end = max((s["t"] for s in samples), default=0.0)
    window = [s for s in samples if s["t"] >= end - train_s]
    per_gpu = {}
    for g in gpus:
        u = [s["util_pct"] for s in window if s["gpu"] == g]
        per_gpu[str(g)] = {"util_mean_pct": round(statistics.fmean(u), 1) if u else None,
                           "busy_share": round(sum(x >= BUSY_PCT for x in u) / len(u), 3)
                           if u else None,
                           "peak_mem_mb": max((s["mem_used_mb"] for s in samples
                                               if s["gpu"] == g), default=None)}
    util = [s["util_pct"] for s in window]
    gpu_s = [n_gpus * t for t in d["times"]]
    tokens = [m * a for m, a in zip(d["lengths"], d["answers"])]
    return {
        "run": run.name, "side": d["side"], "gpus": n_gpus, "steps": len(d["times"]),
        "step_s_mean": round(statistics.fmean(d["times"]), 2),
        "step_s_median": round(statistics.median(d["times"]), 2),
        "gpu_s_per_step": round(statistics.fmean(gpu_s), 2),
        "answer_tokens_per_gpu_s": round(sum(tokens) / sum(gpu_s), 1),
        "answer_len_mean": round(statistics.fmean(d["lengths"]), 1),
        "answers_per_step": round(statistics.fmean(d["answers"]), 1),
        "util_mean_pct": round(statistics.fmean(util), 1) if util else None,
        "busy_share": round(sum(x >= BUSY_PCT for x in util) / len(util), 3) if util else None,
        "nvml_samples_in_window": len(window),
        "usd_per_step": round(statistics.fmean(gpu_s) * usd_per_gpu_hour / 3600, 4),
        "per_gpu": per_gpu,
    }


COLS = ["run", "side", "gpus", "steps", "step_s_mean", "step_s_median", "gpu_s_per_step",
        "answer_tokens_per_gpu_s", "answer_len_mean", "answers_per_step", "util_mean_pct",
        "busy_share", "usd_per_step"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--usd-per-gpu-hour", type=float, required=True,
                    help="GPU price plus its CPU and memory share, per GPU-hour")
    ap.add_argument("--trl-config", type=Path, help="turbo-rl config the TRL runs read")
    a = ap.parse_args(argv)
    rows = [summarise(r, a.usd_per_gpu_hour, a.trl_config) for r in a.runs]
    print("\t".join(COLS))
    for r in rows:
        print("\t".join(str(r[c]) for c in COLS))
    for r in rows:
        print(r["run"], "per GPU:", json.dumps(r["per_gpu"]))
    out = json.dumps(rows, sort_keys=True)
    print(out)
    print("sha256", hashlib.sha256(out.encode()).hexdigest())


if __name__ == "__main__":
    main()
