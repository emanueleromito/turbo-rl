import json

import pytest

from turbo_rl.profiler.events import EventRecorder
from turbo_rl.profiler.nvml import NvmlSampler
from turbo_rl.profiler.summary import nvml_summary, run_summary


def _recorder():
    r = EventRecorder()
    r.begin_step(0, 0.0)
    # gpu 0: generate 0-6, tail-fill train 4-9 (overlaps), sync 9-9.5, idle 9.5-10
    r.interval(0, "generate", 0, 6)
    r.interval(0, "train", 4, 9)
    r.interval(0, "sync", 9, 9.5)
    # gpu 1: generate 0-3 and an interval running past the step end
    r.interval(1, "generate", 0, 3)
    r.interval(1, "train", 8, 12)
    for t in (0.5, 1.5, 2.5):
        r.sample_slots(0, 4, 8, t)
        r.sample_slots(1, 8, 8, t)
    r.add_tokens(100, 2.0)
    r.end_step(0, 10.0)
    return r


def test_shares_sum_to_100_per_gpu_per_step():
    m = _recorder().step_metrics()[0]
    for shares in m["shares_pct"].values():
        assert sum(shares.values()) == pytest.approx(100.0)
    s0 = m["shares_pct"][0]
    assert s0["generate"] == pytest.approx(40.0)  # 0-4, rest overlapped by train
    assert s0["train"] == pytest.approx(50.0)  # 4-9
    assert s0["sync"] == pytest.approx(5.0)
    assert s0["idle"] == pytest.approx(5.0)


def test_other_metrics():
    m = _recorder().step_metrics()[0]
    assert m["step_time_s"] == 10.0
    assert m["tokens_per_s"] == pytest.approx(10.0)
    assert m["slot_fill"] == pytest.approx((0.5 + 1.0) / 2)
    # busy samples hold until the step end: 9.5 s busy on each of two engines
    assert m["bubble_ratio"] == pytest.approx(1 - 19.0 / 20)


def test_run_summary():
    s = run_summary(_recorder().step_metrics(), n_gpus=2, wall_clock_s=3600)
    assert s["gpu_hours"] == 2.0
    assert sum(s["gpu_time_split_pct"].values()) == pytest.approx(100.0)
    assert s["tokens_per_s_per_gpu"] == pytest.approx(5.0)  # 10 tokens/s over two GPUs
    assert s["model_tflops_per_s_per_gpu"] is None and s["mfu"] is None


def test_run_summary_flops_and_mfu():
    from turbo_rl.profiler.summary import flops_per_token

    assert flops_per_token(10, lora=False) == 80 and flops_per_token(10, lora=True) == 60
    s = run_summary(_recorder().step_metrics(), n_gpus=2, wall_clock_s=3600,
                    n_params=10**12, lora=False, peak_tflops=100.0)
    assert s["model_tflops_per_s_per_gpu"] == pytest.approx(5.0 * 8)
    assert s["mfu"] == pytest.approx(0.4)


def test_nvml_sampler_with_fake(tmp_path):
    calls = {"n": 0}

    def fake():
        calls["n"] += 1
        return [
            {"gpu": 0, "util_pct": 90.0, "mem_used_mb": 100.0, "mem_total_mb": 1000.0},
            {"gpu": 1, "util_pct": 10.0, "mem_used_mb": 300.0, "mem_total_mb": 1000.0},
        ]

    s = NvmlSampler(tmp_path / "gpu.jsonl", sampler=fake, hz=200)
    s.start()
    while calls["n"] < 3:
        pass
    samples = s.stop()
    lines = (tmp_path / "gpu.jsonl").read_text().splitlines()
    assert len(lines) == len(samples) >= 6
    assert json.loads(lines[0])["gpu"] == 0
    summ = nvml_summary(samples)
    assert summ["nvml_gpus"] == 2
    assert summ["nvml_approx_busy_share"] == pytest.approx(0.5)
    assert summ["nvml_peak_mem_mb"] == 300.0


def test_nvml_sampler_resumes_its_file(tmp_path):
    path = tmp_path / "gpu.jsonl"
    path.write_text('{"t": 1.0}\n{"t": 2.0}\n{"t": 3.0}\n{"t": 3.')  # killed while writing
    s = NvmlSampler(path, sampler=lambda: [{"gpu": 0}], hz=200)
    s.start(elapsed=2.5)
    while len(s.samples) < 3:
        pass
    samples = s.stop()
    assert [x["t"] for x in samples[:2]] == [1.0, 2.0] and samples[2]["t"] >= 2.5
    assert [json.loads(x) for x in path.read_text().splitlines()] == samples


def test_nvml_sampler_without_gpu(tmp_path, monkeypatch):
    def boom():
        raise RuntimeError("NVML unavailable (test)")

    monkeypatch.setattr("turbo_rl.profiler.nvml.pynvml_sampler", boom)
    s = NvmlSampler(tmp_path / "gpu.jsonl")
    assert "NVML unavailable" in s.unavailable
    s.start()
    assert s.stop() == []
    assert nvml_summary([]) == {"nvml_samples": 0}
