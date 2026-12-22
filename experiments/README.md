# Experiments

Each experiment lives in `experiments/<slug>/`:

    experiments/<slug>/
      code/make_report_assets.py   reads run logs, writes every number, table and figure
      report/main.tex              the technical report (IEEEtran conference class)
      report/refs.bib
      report/numbers.tex           generated macros for numbers in the prose
      report/figures/              generated PDF figures
      report/tables/               generated .tex tables

No number in a report is typed by hand. Run logs (`runs/*/summary.json`, `steps.jsonl`,
`eval.jsonl`) are not committed; they are fetched from the Modal volume into `_local/`.

Build (needs `latexmk`):

    make report

This runs `experiments/first-gpu-runs/code/make_report_assets.py` (prints a SHA-256 of its output),
then `latexmk -pdf` in `report/`. Launching runs costs money: `scripts/modal_run.py` lists the arms.

Current experiments: `first-gpu-runs/`. Results: `docs/STATUS.md`.

## Validation experiment (plan)

**Question.** Does turbo-rl reach the pilot's reward in less wall-clock time, with the same
held-out accuracy?

**Setup, copied from the pilot** (`train_grpo.py` in `rlvr-taskgen`, used unchanged in every arm):
Qwen3-0.6B base, GRPO, one NVIDIA L4 on Modal, the mixed-language training arm, evaluation on
unseen seeds on the 10 held-out tasks and on GSM8K-X.

| Arm | System | GPUs | Seeds | Run so far |
|---|---|---|---|---|
| A | The pilot's TRL script, unchanged | 1 | 3 | 2 seeds |
| B | turbo-rl, strict mode | 1 | 3 | 1 seed |
| C | turbo-rl, carry-over mode | 1 | 3 | no |
| A4 | The pilot's TRL script on 4 GPUs | 4 | 1 | no |
| B2, B4 | turbo-rl, strict mode | 2, 4 | 1 | no |

Carry-over needs LoRA; if the pilot is full fine-tuning, arm C uses LoRA (rank 32) and one extra
strict-mode LoRA run is its control (`--arm B-lora`). Arm B is also run once on two machines if
one with SSH access is available.

**Fairness rules**

- Same model, task seeds, reward guards, sampling settings and Modal image in every arm.
- The prompt selector and straggler stop stay off.
- Arm A is measured with `turbo-rl profile`, so all arms share one instrument.
- Model download and start-up time are reported separately from training time.
- A run that takes more than twice the pilot's duration is stopped and reported as failed.

**Measures.** Primary: time to target (arm A's mean training reward over its last 20 steps).
Secondary: held-out accuracy per language, tokens per second, GPU time split, GPU-hours.

**Pass criterion.** Arm B at least 1.2 times faster than arm A, with held-out accuracy within one
standard deviation of arm A's across seeds. The report states the outcome whichever way it falls.

## Report

Sections: introduction, background, system design, experimental setup, results (speed, quality,
GPU time split, scaling to 4 GPUs, ablation ladder), limitations, reproducibility. Section 5 is
written only from the generated assets after the runs finish. Target length 6 to 8 pages.
