"""Write every number, table and figure of the technical report from the run logs.

    python experiments/first-gpu-runs/code/make_report_assets.py [--runs _local/modal_runs]
        [--pilot ../rlvr-taskgen/_local/out/modal_train] [--out DIR] [--seed 42]

Run from the repo root; --out defaults to experiments/first-gpu-runs/report.

Inputs (none are committed: they are run outputs):
- `<runs>/armB-s1-50steps-fp16`: turbo-rl strict mode, Qwen3-0.6B, 1x L4, 50 steps;
- `<runs>/armB-s1-50steps` and `--bf16-log`: the same in bf16, stopped by the agreement check;
- `<runs>/big-turbo2-s1-15steps`, `<runs>/big-trl2-s1-15steps`: Qwen3-4B, 2x A100 80 GB, 15 steps;
- `<pilot>/train-multi-s{1,2}/log_history.json`: the pilot's own TRL run (arm A), 1x L4.

Writes `<out>/numbers.tex` (macros used in the prose), `<out>/tables/*.tex` and
`<out>/figures/*.pdf`. Prints the SHA-256 of numbers.tex plus the tables. Nothing here is random;
`--seed` is accepted for the project's script convention and only seeds matplotlib's RNG.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from compare_efficiency import _jsonl, summarise  # noqa: E402

COLOURS = ["#257de0", "#f47230", "#00b894", "#7a7a7a"]
USD_PER_GPU_HOUR = {"L4": 1.25, "A100": 3.20}  # Modal list price, GPU + 4 cores + 40 GiB


def macro(name: str, value) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def identical_group_share(path: Path, group: int) -> tuple[int, int]:
    rows = _jsonl(path)
    groups = [rows[i : i + group] for i in range(0, len(rows) - group + 1, group)]
    key = ("task", "lang", "idx", "tokens", "reasoning_chars", "reward")
    same = sum(len({tuple(r[k] for k in key) for r in g}) == 1 for g in groups)
    return same, len(groups)


def pilot_times(path: Path, n: int) -> list[float]:
    hist = json.loads(path.read_text(encoding="utf-8"))
    return [h["step_time"] for h in hist if "step_time" in h][:n]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--runs", type=Path, default=Path("_local/modal_runs"))
    ap.add_argument("--pilot", type=Path, default=Path("../rlvr-taskgen/_local/out/modal_train"))
    ap.add_argument("--out", type=Path, default=Path("experiments/first-gpu-runs/report"))
    ap.add_argument(
        "--bf16-log",
        type=Path,
        default=Path("_local/modal_b_short.log"),
        help="Modal log of the bf16 arm-B run (holds the agreement-check failure)",
    )
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    (a.out / "tables").mkdir(parents=True, exist_ok=True)
    (a.out / "figures").mkdir(parents=True, exist_ok=True)
    m: list[str] = []

    # --- 0.6B, 1x L4: pilot TRL (arm A) vs turbo-rl strict fp16 (arm B) ---
    b_dir = a.runs / "armB-s1-50steps-fp16"
    b_steps = _jsonl(b_dir / "steps.jsonl")
    cfg_b = __import__("yaml").safe_load((b_dir / "config.yaml").read_text(encoding="utf-8"))
    b_t = [s["step_time_s"] for s in b_steps]
    n = len(b_t)
    pa = {s: pilot_times(a.pilot / f"train-multi-s{s}" / "log_history.json", n) for s in (1, 2)}
    pa_mean = [statistics.mean(v) for v in pa.values()]
    m += [
        macro("smallSteps", n),
        macro("smallBMean", f"{statistics.mean(b_t):.2f}"),
        macro("smallBMedian", f"{statistics.median(b_t):.2f}"),
        macro("smallAMeanOne", f"{pa_mean[0]:.2f}"),
        macro("smallAMeanTwo", f"{pa_mean[1]:.2f}"),
        macro("smallRatio", f"{statistics.mean(pa_mean) / statistics.mean(b_t):.2f}"),
    ]
    b_share = {
        k: statistics.mean(s["shares_pct"]["0"][k] for s in b_steps)
        for k in ("generate", "train", "sync", "idle")
    }
    m += [
        macro(
            "smallBZeroVar",
            f"{100 * statistics.mean(s['zero_variance_share'] for s in b_steps):.0f}",
        ),
        macro("smallBSlotFill", f"{statistics.mean(s['slot_fill'] for s in b_steps):.2f}"),
        macro("smallBRewardErrors", b_steps[-1].get("reward_errors", 0)),  # cumulative counter
        macro(
            "smallBAnswers",
            sum(len(s["prompts"]) for s in b_steps) * cfg_b["rollout"]["group_size"],
        ),
    ]

    # bf16 run: stopped by the agreement check before step 1; the gap is only in the Modal log
    bf16_steps = a.runs / "armB-s1-50steps" / "steps.jsonl"
    m.append(macro("bfSteps", len(_jsonl(bf16_steps)) if bf16_steps.exists() else 0))
    hit = (
        re.search(
            r"agreement check failed: mean \|engine - trainer\| log-prob ([0-9.]+)",
            a.bf16_log.read_text(encoding="utf-8", errors="replace"),
        )
        if a.bf16_log.exists()
        else None
    )
    m.append(macro("bfGap", hit.group(1) if hit else "n/a"))
    m.append(macro("agreeMax", cfg_b["train"].get("agreement_max_gap", 0.02)))

    # --- 4B, 2x A100: turbo-rl carry-over vs TRL ---
    tdir, rdir = a.runs / "big-turbo2-s1-15steps", a.runs / "big-trl2-s1-15steps"
    trl_cfg = Path("configs/big_carryover.yaml")
    st = summarise(tdir, USD_PER_GPU_HOUR["A100"])
    sr = summarise(rdir, USD_PER_GPU_HOUR["A100"], trl_cfg)
    summ = json.loads((tdir / "summary.json").read_text(encoding="utf-8"))
    split = summ["gpu_time_split_pct"]
    t_steps = _jsonl(tdir / "steps.jsonl")
    zv = [s["zero_variance_share"] for s in t_steps]
    same0, tot0 = identical_group_share(rdir / "train" / "rewards.jsonl", 8)
    same1, tot1 = identical_group_share(rdir / "train" / "rewards_rank1.jsonl", 8)
    hist = json.loads((rdir / "train" / "log_history.json").read_text(encoding="utf-8"))
    trl_zero = [h["frac_reward_zero_std"] for h in hist if "frac_reward_zero_std" in h]
    m += [
        macro("bigTurboStep", f"{st['step_s_mean']:.1f}"),
        macro("bigTrlStep", f"{sr['step_s_mean']:.1f}"),
        macro("bigTurboUtil", f"{st['util_mean_pct']:.0f}"),
        macro("bigTrlUtil", f"{sr['util_mean_pct']:.0f}"),
        macro("bigGen", f"{split['generate']:.1f}"),
        macro("bigTrain", f"{split['train']:.1f}"),
        macro("bigSync", f"{split['sync']:.1f}"),
        macro("bigIdle", f"{split['idle']:.2f}"),
        macro("bigSlotFill", f"{summ['slot_fill_mean']:.2f}"),
        macro("bigAgree", f"{summ['agreement_check_gap']:.4f}"),
        macro("bigZeroVarMean", f"{100 * statistics.mean(zv):.0f}"),
        macro("bigZeroVarAll", sum(z == 1.0 for z in zv)),
        macro("bigSteps", len(t_steps)),
        macro("trlSameGroups", same0 + same1),
        macro("trlGroups", tot0 + tot1),
        macro("trlZeroStdMin", f"{min(trl_zero):.2f}"),
        macro("bigTurboTrain", json.loads((tdir / "times.json").read_text())["train_s"]),
        macro("bigTrlTrain", json.loads((rdir / "times.json").read_text())["train_s"]),
    ]

    # --- table: runs ---
    rows = [
        ("Arm A, TRL (pilot), seed 1", "0.6B", "1 L4", n, f"{pa_mean[0]:.2f}", "--", "valid"),
        ("Arm A, TRL (pilot), seed 2", "0.6B", "1 L4", n, f"{pa_mean[1]:.2f}", "--", "valid"),
        (
            "Arm B, turbo-rl strict, fp16",
            "0.6B",
            "1 L4",
            n,
            f"{statistics.mean(b_t):.2f}",
            f"{summarise(b_dir, USD_PER_GPU_HOUR['L4'])['util_mean_pct']:.0f}",
            "valid",
        ),
        ("Arm B, turbo-rl strict, bf16", "0.6B", "1 L4", 0, "--", "--", "stopped"),
        (
            "turbo-rl carry-over",
            "4B",
            "2 A100",
            st["steps"],
            f"{st['step_s_mean']:.1f}",
            f"{st['util_mean_pct']:.0f}",
            "valid",
        ),
        (
            "TRL",
            "4B",
            "2 A100",
            sr["steps"],
            f"{sr['step_s_mean']:.1f}",
            f"{sr['util_mean_pct']:.0f}",
            "invalid",
        ),
    ]
    tab = [
        "\\begin{tabular}{@{}llcrrrl@{}}",
        "\\toprule",
        "Run & Model & GPUs & Steps & s/step & Util.\\,\\% & Status \\\\",
        "\\midrule",
    ]
    tab += [" & ".join(str(c) for c in r) + " \\\\" for r in rows]
    tab += ["\\bottomrule", "\\end{tabular}"]
    runs_tex = "\n".join(tab) + "\n"
    (a.out / "tables" / "runs.tex").write_text(runs_tex, encoding="utf-8")

    split_rows = [("0.6B, strict, 1 L4", b_share), ("4B, carry-over, 2 A100", split)]
    tab = [
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Run & Generate & Train & Sync & Idle \\\\",
        "\\midrule",
    ]
    tab += [
        f"{name} & "
        + " & ".join(
            f"{s[k]:.2f}" if k == "idle" else f"{s[k]:.1f}"
            for k in ("generate", "train", "sync", "idle")
        )
        + " \\\\"
        for name, s in split_rows
    ]
    tab += ["\\bottomrule", "\\end{tabular}"]
    split_tex = "\n".join(tab) + "\n"
    (a.out / "tables" / "split.tex").write_text(split_tex, encoding="utf-8")

    numbers = (
        "% written by experiments/first-gpu-runs/code/make_report_assets.py; do not edit\n"
        + "\n".join(m)
        + "\n"
    )
    (a.out / "numbers.tex").write_text(numbers, encoding="utf-8")

    # --- figure: step time per step ---
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    np.random.seed(a.seed)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.5,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9))
    small = [
        ("TRL pilot s1", pa[1], COLOURS[0], "-"),
        ("TRL pilot s2", pa[2], COLOURS[3], "-"),
        ("turbo-rl strict", b_t, COLOURS[1], "-"),
    ]
    big = [
        ("turbo-rl carry-over", [s["step_time_s"] for s in t_steps], COLOURS[1], "-"),
        (
            "TRL (invalid)",
            [s["step_time_s"] for s in _jsonl(rdir / "train" / "step_times.jsonl")],
            COLOURS[0],
            "--",
        ),
    ]
    for ax, series, title in ((axes[0], small, "0.6B, 1 L4"), (axes[1], big, "4B, 2 A100")):
        for name, ys, c, ls in series:
            ax.plot(range(1, len(ys) + 1), ys, color=c, linestyle=ls, linewidth=0.8, label=name)
        ax.set_title(title, fontsize=7.5, pad=2)
        ax.set_xlabel("Step")
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.4)
        ax.set_axisbelow(True)
        ax.tick_params(length=2, width=0.4, pad=1.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(
            frameon=False,
            fontsize=5.5,
            loc="lower right" if ax is axes[1] else "upper left",
            handlelength=1.5,
        )
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Step time (s)")
    fig.tight_layout(pad=0.2)
    fig.savefig(a.out / "figures" / "step_times.pdf", metadata={"CreationDate": None})

    print(numbers + runs_tex + split_tex)
    print("sha256=" + hashlib.sha256((numbers + runs_tex + split_tex).encode("utf-8")).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
