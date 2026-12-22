"""Write every number, table and figure of the technical report from the run logs.

    python experiments/first-gpu-runs/code/make_report_assets.py [--runs _local/modal_runs]
        [--out DIR] [--seed 42]

Run from the repo root; --out defaults to experiments/first-gpu-runs/report.

Inputs (none are committed: they are run outputs):
`<runs>/big-turbo2-s1-15steps` and `<runs>/big-trl2-s1-15steps`, the turbo-rl and TRL runs of
Qwen3-4B on 2x A100 80 GB for 15 steps, `<runs>/big-turbo-zero2-s1-15steps`, the same turbo-rl
run with `train.train_zero_advantage: true` (it also trains on groups with no reward variance),
and `<runs>/big-trl2-s1-15steps-invalid`, the first TRL run, whose launcher bug made every answer
of a group identical.

Writes `<out>/numbers.tex` (macros used in the prose), `<out>/tables/runs.tex` and
`<out>/figures/step_times.pdf`, and prints the SHA-256 of numbers.tex plus the table. Nothing here
is random; `--seed` follows the project's script convention and only seeds matplotlib's RNG.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from compare_efficiency import _jsonl, summarise  # noqa: E402

COLOURS = ["#257de0", "#f47230", "#00b894", "#7a7a7a"]
USD_PER_GPU_HOUR = {"A100": 3.20}  # Modal list price, GPU + 4 cores + 40 GiB


def macro(name: str, value) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def identical_group_share(path: Path, group: int) -> tuple[int, int]:
    rows = _jsonl(path)
    groups = [rows[i : i + group] for i in range(0, len(rows) - group + 1, group)]
    key = ("task", "lang", "idx", "tokens", "reasoning_chars", "reward")
    same = sum(len({tuple(r[k] for k in key) for r in g}) == 1 for g in groups)
    return same, len(groups)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--runs", type=Path, default=Path("_local/modal_runs"))
    ap.add_argument("--out", type=Path, default=Path("experiments/first-gpu-runs/report"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    (a.out / "tables").mkdir(parents=True, exist_ok=True)
    (a.out / "figures").mkdir(parents=True, exist_ok=True)
    m: list[str] = []
    # --- 4B, 2x A100: turbo-rl carry-over vs TRL ---
    tdir, rdir = a.runs / "big-turbo2-s1-15steps", a.runs / "big-trl2-s1-15steps"
    trl_cfg = Path("configs/big_carryover.yaml")
    st = summarise(tdir, USD_PER_GPU_HOUR["A100"])
    sr = summarise(rdir, USD_PER_GPU_HOUR["A100"], trl_cfg)
    summ = json.loads((tdir / "summary.json").read_text(encoding="utf-8"))
    cfg = __import__("yaml").safe_load((tdir / "config.yaml").read_text(encoding="utf-8"))
    split = summ["gpu_time_split_pct"]
    t_steps = _jsonl(tdir / "steps.jsonl")
    zdir = a.runs / "big-turbo-zero2-s1-15steps"
    sz = summarise(zdir, USD_PER_GPU_HOUR["A100"])
    z_summ = json.loads((zdir / "summary.json").read_text(encoding="utf-8"))
    z_cfg = __import__("yaml").safe_load((zdir / "config.yaml").read_text(encoding="utf-8"))
    if not z_cfg["train"].get("train_zero_advantage"):
        raise SystemExit(f"{zdir} was not run with train.train_zero_advantage")
    z_steps = _jsonl(zdir / "steps.jsonl")
    zv = [s["zero_variance_share"] for s in t_steps]

    def trl_groups(d: Path) -> tuple[int, int, list[float]]:
        same0, tot0 = identical_group_share(d / "train" / "rewards.jsonl", 8)
        same1, tot1 = identical_group_share(d / "train" / "rewards_rank1.jsonl", 8)
        hist = json.loads((d / "train" / "log_history.json").read_text(encoding="utf-8"))
        zero = [h["frac_reward_zero_std"] for h in hist if "frac_reward_zero_std" in h]
        return same0 + same1, tot0 + tot1, zero

    trl_same, trl_tot, trl_zero = trl_groups(rdir)
    bad_same, bad_tot, bad_zero = trl_groups(a.runs / "big-trl2-s1-15steps-invalid")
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
        macro("agreeMax", cfg["check"]["agreement_max_gap"]),
        macro("agreeSamples", cfg["check"]["agreement_samples"]),
        macro("bigZeroVarMean", f"{100 * statistics.mean(zv):.0f}"),
        macro("bigZeroVarAll", sum(z == 1.0 for z in zv)),
        macro("bigSteps", len(t_steps)),
        macro("trlSameGroups", trl_same),
        macro("trlGroups", trl_tot),
        macro("trlZeroStdMean", f"{100 * statistics.mean(trl_zero):.0f}"),
        macro("badSameGroups", bad_same),
        macro("badGroups", bad_tot),
        macro("badZeroStdMin", f"{min(bad_zero):.2f}"),
        macro("bigSpeedup", f"{sr['step_s_mean'] / st['step_s_mean']:.2f}"),
        macro("bigTurboTokRate", f"{st['answer_tokens_per_gpu_s']:.0f}"),
        macro("bigTrlTokRate", f"{sr['answer_tokens_per_gpu_s']:.0f}"),
        macro("bigTurboLen", f"{st['answer_len_mean']:.0f}"),
        macro("bigTrlLen", f"{sr['answer_len_mean']:.0f}"),
        macro("bigTurboUsd", f"{st['usd_per_step']:.3f}"),
        macro("bigTrlUsd", f"{sr['usd_per_step']:.3f}"),
        macro("zeroStep", f"{sz['step_s_mean']:.1f}"),
        macro("zeroTokRate", f"{sz['answer_tokens_per_gpu_s']:.0f}"),
        macro("zeroLen", f"{sz['answer_len_mean']:.0f}"),
        macro("zeroUsd", f"{sz['usd_per_step']:.3f}"),
        macro("zeroTrainPct", f"{z_summ['gpu_time_split_pct']['train']:.1f}"),
        macro("zeroGenPct", f"{z_summ['gpu_time_split_pct']['generate']:.1f}"),
        macro("zeroZeroVarMean",
              f"{100 * statistics.mean(s['zero_variance_share'] for s in z_steps):.0f}"),
        macro("zeroSpeedup", f"{sr['step_s_mean'] / sz['step_s_mean']:.2f}"),
        macro("skipFwd", f"{statistics.mean(s['forwarded_rollouts'] for s in t_steps):.1f}"),
        macro("zeroFwd", f"{statistics.mean(s['forwarded_rollouts'] for s in z_steps):.1f}"),
        macro("zeroTrain", json.loads((zdir / "times.json").read_text())["train_s"]),
        macro("bigTurboTrain", json.loads((tdir / "times.json").read_text())["train_s"]),
        macro("bigTrlTrain", json.loads((rdir / "times.json").read_text())["train_s"]),
    ]

    # --- table: runs ---
    rows = [
        (
            name,
            f"{x['step_s_mean']:.1f}",
            f"{x['answer_len_mean']:.0f}",
            f"{x['answer_tokens_per_gpu_s']:.0f}",
            f"{x['util_mean_pct']:.0f}",
        )
        for name, x in (("turbo-rl, skips groups", st), ("turbo-rl, all groups", sz),
                        ("TRL", sr))
    ]
    tab = [
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Run & s/step & Answer len. & Tok./GPU-s & Util.\\,\\% \\\\",
        "\\midrule",
    ]
    tab += [" & ".join(str(c) for c in r) + " \\\\" for r in rows]
    tab += ["\\bottomrule", "\\end{tabular}"]
    runs_tex = "\n".join(tab) + "\n"
    (a.out / "tables" / "runs.tex").write_text(runs_tex, encoding="utf-8")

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
    fig, ax = plt.subplots(figsize=(3.4, 1.8))
    big = [
        ("turbo-rl, skips groups", [s["step_time_s"] for s in t_steps], COLOURS[1], "-"),
        ("turbo-rl, all groups", [s["step_time_s"] for s in z_steps], COLOURS[2], "-."),
        (
            "TRL",
            [s["step_time_s"] for s in _jsonl(rdir / "train" / "step_times.jsonl")],
            COLOURS[0],
            "--",
        ),
    ]
    for name, ys, c, ls in big:
        ax.plot(range(1, len(ys) + 1), ys, color=c, linestyle=ls, linewidth=0.8, label=name)
    ax.set_xlabel("Step")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.4)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, width=0.4, pad=1.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(
        frameon=False,
        fontsize=5.5,
        loc="lower right",
        handlelength=1.5,
    )
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Step time (s)")
    fig.tight_layout(pad=0.2)
    fig.savefig(a.out / "figures" / "step_times.pdf", metadata={"CreationDate": None})

    print(numbers + runs_tex)
    print("sha256=" + hashlib.sha256((numbers + runs_tex).encode("utf-8")).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
