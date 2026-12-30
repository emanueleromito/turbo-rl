"""The `turbo-rl report` table, and a static HTML page with curves for one or more runs.

Reading (`read_jsonl`, `table`), drawing (`curve`) and the page around them (`page`) are kept
apart. The page needs no JavaScript and loads nothing from elsewhere.
"""

from __future__ import annotations

import json
import math
from html import escape
from pathlib import Path

COLUMNS = ["steps", "wall_clock_s", "gpu_hours", "step_time_mean_s", "generate", "train",
           "sync", "idle", "slot_fill_mean", "bubble_ratio_mean", "tokens_per_s",
           "reward_mean_last20", "agreement_check_gap", "time_to_target_s"]
STEP_METRICS = ["reward_mean", "zero_variance_share", "truncated_share",
                "completion_tokens_mean", "loss", "grad_norm", "agreement_gap", "step_time_s",
                "tokens_per_s", "slot_fill"]
MAX_POINTS = 500
_COLOURS = ["#1f77b4", "#e6750e", "#2ca02c", "#d62728", "#9467bd", "#a8705f", "#d357ab",
            "#159eae"]
_DASHES = ["none", "7 3", "2 3", "9 3 2 3"]  # the next one each time the colours start again

_CSS = """
body { font-family: sans-serif; margin: 2em; background: #fff; color: #1a1a1a; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; }
th, td { border: 1px solid #8888; padding: 0.3em 0.6em; text-align: right; }
svg { display: block; max-width: 100%; height: auto; overflow: visible; }
svg text { fill: currentColor; font-size: 12px; }
@media (prefers-color-scheme: dark) { body { background: #161616; color: #e6e6e6; } }
"""


def read_jsonl(path: Path) -> list[dict]:
    """The rows of a .jsonl file, or none if there is no file. A last line that is only half
    written (the run is still going, or it died) is left out."""
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [line for line in text.split("\n") if line.strip()]
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i < len(lines) - 1:
                raise
    return rows


def _time_to_target(run_dir: Path, target: float) -> float | None:
    """Seconds until the 20-step mean training reward first reaches `target`."""
    steps = read_jsonl(run_dir / "steps.jsonl")
    elapsed = 0.0
    for i, s in enumerate(steps):
        elapsed += s.get("step_time_s") or 0.0
        window = [x.get("reward_mean") for x in steps[max(0, i - 19) : i + 1]]
        if i >= 19 and None not in window and sum(window) / len(window) >= target:
            return elapsed
    return None


def _fmt(v) -> str:
    return "-" if v is None else f"{v:.4g}" if isinstance(v, float) else str(v)


def table(
    run_dirs: list[Path],
    names: list[str],
    target: float | None = None,
    unfinished_ok: bool = False,
) -> tuple[list[str], list[list[str]]]:
    """The column names and one row of texts per run, from each run's summary.json.

    With `unfinished_ok`, a run without summary.json gets "-" in every column but its name.
    """
    rows = []
    for d, name in zip(run_dirs, names):
        path = d / "summary.json"
        if unfinished_ok and not path.is_file():
            rows.append({"run": name})
            continue
        s = json.loads(path.read_text(encoding="utf-8"))
        split = s.get("gpu_time_split_pct") or {}
        row = {"run": name, **{k: s.get(k) for k in COLUMNS}, **split}
        row["time_to_target_s"] = _time_to_target(d, target) if target is not None else None
        evals = s.get("eval_accuracy") or {}
        if evals:
            row.update({f"eval:{k}": v for k, v in evals[max(evals, key=int)].items()})
        rows.append(row)
    keys = ["run", *COLUMNS, *sorted({k for r in rows for k in r if k.startswith("eval:")})]
    return keys, [[_fmt(r.get(k)) for k in keys] for r in rows]


def labels(run_dirs: list[Path]) -> list[str]:
    """The directory names, with " (2)", " (3)" and so on added where two are the same."""
    out: list[str] = []
    for d in run_dirs:
        name = d.resolve().name
        label, n = name, 1
        while label in out:
            n += 1
            label = f"{name} ({n})"
        out.append(label)
    return out


def _esc(text: str) -> str:
    # control characters and lone surrogates are not allowed in XML or UTF-8
    return escape("".join(c if c.isprintable() else "\ufffd" for c in str(text)))


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def _thin(points: list) -> list:
    """Every k-th point and the last one, at most `MAX_POINTS` in all."""
    if len(points) <= MAX_POINTS:
        return points
    k = math.ceil(len(points) / (MAX_POINTS - 1))
    return points[::k] + ([points[-1]] if (len(points) - 1) % k else [])


def curve(title: str, series: dict[str, list[tuple]]) -> str:
    """A heading and one inline SVG line chart, with a legend. Empty if there is no value to draw.

    `series` maps a run name to its `(x, y)` points. The place of a name in `series` sets its
    colour and dash pattern, so pass every run in the same order to every chart, also a run
    with no points. A y that is None, NaN or infinite leaves a gap.
    """
    lines = {name: _thin(points) for name, points in series.items()}
    drawn = [(x, y) for points in lines.values() for x, y in points if _finite(y)]
    if not drawn:
        return ""
    xs, ys = [x for x, _ in drawn], [y for _, y in drawn]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    left, right, top, bottom = 80, 620, 10, 210

    def place(x, y) -> str:
        px = left + (right - left) * ((x - x0) / (x1 - x0) if x1 > x0 else 0.5)
        py = bottom - (bottom - top) * ((y - y0) / (y1 - y0) if y1 > y0 else 0.5)
        return f"{px:.1f} {py:.1f}"

    height = bottom + 45 + 18 * len(lines)
    out = [
        f'<h2>{_esc(title)}</h2>\n<svg viewBox="0 0 640 {height}" width="640" height="{height}">',
        f'<path d="M{left} {top}V{bottom}H{right}" fill="none" stroke="currentColor"/>',
        f'<text x="{left - 6}" y="{top + 8}" text-anchor="end">{y1:.4g}</text>',
        f'<text x="{left - 6}" y="{bottom}" text-anchor="end">{y0:.4g}</text>',
        f'<text x="{left}" y="{bottom + 16}">{x0:.6g}</text>',
        f'<text x="{right}" y="{bottom + 16}" text-anchor="end">{x1:.6g}</text>',
        f'<text x="{(left + right) // 2}" y="{bottom + 16}" text-anchor="middle">step</text>',
    ]
    for i, (name, points) in enumerate(lines.items()):
        colour = _COLOURS[i % len(_COLOURS)]
        dash = _DASHES[i // len(_COLOURS) % len(_DASHES)]
        stroke = f'stroke="{colour}" stroke-width="2" stroke-dasharray="{dash}"'
        parts: list[list[str]] = [[]]
        for x, y in points:
            if _finite(y):
                parts[-1].append(place(x, y))
            elif parts[-1]:
                parts.append([])
        out.append(f"<g><title>{_esc(name)}</title>")
        path = "".join("M" + "L".join(p) for p in parts if len(p) > 1)
        if path:
            out.append(f'<path class="line" d="{path}" fill="none" {stroke}/>')
        for p in parts:
            if len(p) == 1:  # a point between two gaps: a line would not show it
                cx, cy = p[0].split()
                out.append(f'<circle cx="{cx}" cy="{cy}" r="3" fill="{colour}"/>')
        y = bottom + 40 + 18 * i
        out.append(f'<line class="key" x1="{left}" y1="{y}" x2="{left + 36}" y2="{y}" {stroke}/>')
        out.append(f'<text x="{left + 44}" y="{y + 4}">{_esc(name)}</text></g>')
    out.append("</svg>")
    return "\n".join(out)


def page(title: str, body: str) -> str:
    """A whole HTML document. `title` is escaped, `body` is HTML and goes in as it is."""
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{_esc(title)}</title>\n<style>{_CSS}</style>\n</head>\n"
        f"<body>\n<h1>{_esc(title)}</h1>\n{body}\n</body>\n</html>\n"
    )


def _eval_points(rows: list[dict]) -> dict[str, list[tuple]]:
    """Accuracy of each split after each step. Rows added by `turbo-rl eval` are left out."""
    from turbo_rl.eval import split_means

    by_step: dict[int, list[dict]] = {}
    for r in rows:
        if not r.get("rerun") and r.get("n"):
            acc = r["accuracy"] if _finite(r.get("accuracy")) else math.nan
            by_step.setdefault(r["step"], []).append({**r, "accuracy": acc})
    out: dict[str, list[tuple]] = {}
    for step in sorted(by_step):
        for split, acc in split_means(by_step[step]).items():
            out.setdefault(split, []).append((step, acc))
    return out


def runs_html(run_dirs: list[Path], target: float | None = None) -> str:
    """The body of the report: the summary table, then one chart per metric that a run has."""
    names = labels(run_dirs)
    keys, rows = table(run_dirs, names, target, unfinished_ok=True)
    out = ['<div class="scroll"><table>',
           "<tr>" + "".join(f"<th>{_esc(k)}</th>" for k in keys) + "</tr>"]
    out += ["<tr>" + "".join(f"<td>{_esc(v)}</td>" for v in row) + "</tr>" for row in rows]
    out.append("</table></div>")
    steps = {n: read_jsonl(d / "steps.jsonl") for n, d in zip(names, run_dirs)}
    evals = {n: _eval_points(read_jsonl(d / "eval.jsonl")) for n, d in zip(names, run_dirs)}
    charts = {m: {n: [(r["step"], r.get(m)) for r in steps[n]] for n in names}
              for m in STEP_METRICS}
    splits = sorted({split for points in evals.values() for split in points})
    evals_by_split = {f"eval:{s}": {n: evals[n].get(s, []) for n in names} for s in splits}
    # the reward first, then how it holds up in evaluation, then the rest
    ordered = {"reward_mean": charts.pop("reward_mean"), **evals_by_split, **charts}
    out += [chart for title, series in ordered.items() if (chart := curve(title, series))]
    return "\n".join(out)
