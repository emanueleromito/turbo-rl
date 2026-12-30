"""The `turbo-rl report` table, and a static HTML page with curves and sampled answers for one or
more runs.

Reading (`read_jsonl`, `table`), drawing (`curve`) and the page around them (`page`) are kept
apart. The page needs no JavaScript and loads nothing from elsewhere.
"""

from __future__ import annotations

import json
import math
import unicodedata
from html import escape
from pathlib import Path

COLUMNS = ["steps", "wall_clock_s", "gpu_hours", "step_time_mean_s", "generate", "train",
           "sync", "idle", "slot_fill_mean", "bubble_ratio_mean", "tokens_per_s",
           "reward_mean_last20", "agreement_check_gap", "time_to_target_s"]
STEP_METRICS = ["reward_mean", "zero_variance_share", "truncated_share",
                "completion_tokens_mean", "loss", "grad_norm", "agreement_gap", "step_time_s",
                "tokens_per_s", "slot_fill"]
MAX_POINTS = 500
MAX_TOKENS, MAX_CHARS = 4000, 20000  # shown of one sampled answer
_P_BOUNDS = (0.9, 0.5, 0.2, 0.05)  # a token below the first i of these gets the CSS class p{i}
_P_LABELS = ("0.9 or more", "0.5 to 0.9", "0.2 to 0.5", "0.05 to 0.2", "below 0.05")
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
summary { cursor: pointer; margin: 0.3em 0; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; border: 1px solid #8888; padding: 0.6em; }
.p1 { background: rgba(230, 117, 14, 0.15); }
.p2 { background: rgba(230, 117, 14, 0.3); }
.p3 { background: rgba(230, 117, 14, 0.5); }
.p4 { background: rgba(230, 117, 14, 0.7); }
.legend span { border: 1px solid #8888; padding: 0 0.3em; }
.note, .cut { font-style: italic; }
.cut { color: #d62728; font-weight: bold; }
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


def page(title: str, body: str, head: str = "") -> str:
    """A whole HTML document. `title` is escaped, `body` and `head` (more elements for <head>)
    are HTML and go in as they are."""
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"{head}<title>{_esc(title)}</title>\n<style>{_CSS}</style>\n</head>\n"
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


def _keep_space(text: str) -> str:
    """Escaped text for an element with `white-space: pre-wrap`: unlike `_esc`, line breaks,
    tabs and every kind of space stay."""
    clean = "".join(c if c in "\n\r\t" or unicodedata.category(c) not in ("Cc", "Cs") else "\ufffd"
                    for c in text)
    # a written \r would be read back as a line break of its own
    return escape(clean).replace("\r", "&#13;")


def _token_span(text: str, logprob) -> str:
    if not isinstance(logprob, (int, float)) or math.isnan(logprob):
        return f"<span>{_keep_space(text)}</span>"
    p = math.exp(min(logprob, 0.0))
    level = sum(p < bound for bound in _P_BOUNDS)
    return f'<span class="p{level}" title="p={p:.3f}">{_keep_space(text)}</span>'


def _tokens_of(row: dict) -> tuple[list, list] | None:
    """The token texts and log-probs of a line of samples.jsonl, if it has one of each per
    token."""
    texts, logprobs = row.get("token_texts"), row.get("logprobs")
    if isinstance(texts, list) and isinstance(logprobs, list) and texts:
        if len(texts) == len(logprobs):
            return texts, logprobs
    return None


def _pre(body: str) -> str:
    # the parser drops a line break right after <pre>, so one is added for it to drop
    return f"<pre>\n{body}</pre>"


def sample_html(row: dict) -> str:
    """One line of samples.jsonl as a closed <details>. Fields that the line lacks are left
    out."""
    head = []
    if row.get("step") is not None:
        head.append(f"step {row['step']}")
    if "split" in row:
        head.append(f"evaluation ({row['split']})" if row["split"] else "training")
    head += [str(row[k]) for k in ("task", "language") if row.get(k)]
    if row.get("reward") is not None:
        head.append(f"reward {_fmt(row['reward'])}")
    tokens = _tokens_of(row)
    count = row.get("tokens")
    if count is None and tokens:
        count = len(tokens[0])
    if count is not None:
        head.append(f"{count} tokens")
    reason = row.get("finish_reason")
    if reason:
        head.append(str(reason))
    out = [f"<details>\n<summary>{_esc(' | '.join(head) or 'answer')}</summary>"]
    text = str(row.get("text") or "")
    # a character split over several tokens is U+FFFD in each of them, and whole only in `text`
    split_chars = bool(tokens and text) and (
        sum(str(t).count("\ufffd") for t in tokens[0]) > text.count("\ufffd"))
    if split_chars or not tokens:
        out.append(_pre(_keep_space(text[:MAX_CHARS])))
        if len(text) > MAX_CHARS:
            out.append(f'<p class="note">{len(text) - MAX_CHARS} characters left out</p>')
    if split_chars:
        out.append('<p class="note">Some characters are split over several tokens. '
                   "The answer is above, its tokens below.</p>")
    if tokens:
        spans, chars = [], 0
        for token, logprob in zip(*tokens):
            chars += len(str(token))
            if len(spans) == MAX_TOKENS or chars > MAX_CHARS:
                break
            spans.append(_token_span(str(token), logprob))
        out.append(_pre("".join(spans)))
        if len(spans) < len(tokens[0]):
            out.append(f'<p class="note">{len(tokens[0]) - len(spans)} tokens left out</p>')
    if reason in ("length", "cancelled"):
        out.append(f'<p class="cut">&#9986; answer cut off ({reason})</p>')
    out.append("</details>")
    return "\n".join(out)


def _newest_first(rows: list[dict]) -> list[dict]:
    """By step, highest first; lines of one step keep their order, lines without one go last."""
    return sorted(rows, key=lambda r: r["step"] if _finite(r.get("step")) else -math.inf,
                  reverse=True)


def samples_html(rows: list[dict], limit: int | None = None) -> str:
    """The lines of samples.jsonl, newest step first, after a legend for the token colours if
    one of them has tokens. `limit` keeps only that many of the newest."""
    rows = _newest_first(rows)[:limit]
    out = []
    if any(_tokens_of(r) for r in rows):
        keys = " ".join(f'<span class="p{i}">{escape(label)}</span>'
                        for i, label in enumerate(_P_LABELS))
        out.append(f'<p class="legend">Token probability p: {keys}</p>')
    out += [sample_html(r) for r in rows]
    return "\n".join(out)


def runs_html(run_dirs: list[Path], target: float | None = None, samples: int = 20) -> str:
    """The body of the report: the summary table, one chart per metric that a run has, then the
    newest `samples` answers of each run that has samples.jsonl (0 = none)."""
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
    if samples > 0:
        for name, d in zip(names, run_dirs):
            answers = _newest_first(read_jsonl(d / "samples.jsonl"))
            if answers:
                out.append(f"<h2>Sampled answers: {_esc(name)}</h2>")
                out.append(samples_html(answers[:samples]))
    return "\n".join(out)
