import json
import re
import xml.etree.ElementTree as ET

from typer.testing import CliRunner

from turbo_rl.cli import app
from turbo_rl.report import curve, labels, page, runs_html


def _run(path, steps, evals=(), summary=None, tail=""):
    path.mkdir(parents=True)
    for name, rows in (("steps.jsonl", steps), ("eval.jsonl", evals)):
        text = "".join(json.dumps(r) + "\n" for r in rows)
        (path / name).write_text(text + tail, encoding="utf-8")
    if summary is not None:
        (path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return path


def _svgs(text):
    return [ET.fromstring(s) for s in re.findall(r"<svg.*?</svg>", text, re.S)]


def _points(svg):
    drawn = sum(len(re.findall("[ML]", p.get("d"))) for p in svg.iter("path")
                if p.get("class") == "line")
    return drawn + len(list(svg.iter("circle")))


def test_report_html(tmp_path):
    summary = {"steps": 2, "reward_mean_last20": 0.4321,
               "eval_accuracy": {"2": {"held_out": 0.75}}}
    steps = [{"step": 1, "reward_mean": 0.1, "loss": None},
             {"step": 2, "reward_mean": float("nan"), "loss": float("inf")}]
    evals = [{"step": 2, "split": "held_out", "n": 4, "accuracy": 0.75}]
    done = _run(tmp_path / "done", steps, evals, summary)
    going = _run(tmp_path / "going", steps[:1], tail='{"step": 2, "rew')
    out = tmp_path / "report.html"
    res = CliRunner().invoke(app, ["report", str(done), str(going), "--html", str(out)])
    assert res.exit_code == 0, res.output
    assert res.output.strip() == f"wrote {out}"
    text = out.read_text(encoding="utf-8")
    assert "<td>done</td>" in text and "<td>going</td><td>-</td>" in text
    assert "<td>0.4321</td>" in text and "<td>0.75</td>" in text
    assert re.findall("<h2>(.*?)</h2>", text) == ["reward_mean", "eval:held_out"]
    assert len(_svgs(text)) == 2
    for banned in ("<script", "http://", "https://"):
        assert banned not in text


def test_text_output(tmp_path):
    run = _run(tmp_path / "a", [], summary={"steps": 3, "gpu_hours": 0.5})
    res = CliRunner().invoke(app, ["report", str(run)])
    assert res.exit_code == 0, res.output
    header, row = res.output.strip().splitlines()
    assert header.split("\t")[:4] == ["run", "steps", "wall_clock_s", "gpu_hours"]
    assert row.split("\t")[:4] == ["a", "3", "-", "0.5"]
    unfinished = _run(tmp_path / "b", [])
    assert CliRunner().invoke(app, ["report", str(unfinished)]).exit_code != 0


def test_escaping():
    name = "<script>x</script>"
    text = page(name, curve(f"eval:{name}", {name: [(1, 0.5), (2, 0.6)]}))
    assert "<script" not in text and "&lt;script&gt;" in text
    assert len(_svgs(text)) == 1


def test_points_are_limited_and_single_step_shows():
    for n in (1, 500, 501, 999, 5000):
        (svg,) = _svgs(curve("loss", {"a": [(i, float(i)) for i in range(n)]}))
        assert _points(svg) == n if n <= 500 else _points(svg) <= 500
        assert f">{n - 1}</text>" in ET.tostring(svg, encoding="unicode")  # the last is kept
    assert curve("loss", {"a": [(1, None), (2, float("nan"))]}) == ""


def test_legend_keys_differ_between_first_and_ninth_run():
    series = {f"run{i}": [(1, i), (2, i + 1)] for i in range(9)}
    (svg,) = _svgs(curve("loss", series))
    keys = [(k.get("stroke"), k.get("stroke-dasharray")) for k in svg.iter("line")]
    lines = [(p.get("stroke"), p.get("stroke-dasharray")) for p in svg.iter("path")
             if p.get("class") == "line"]
    assert keys == lines and len(set(keys)) == 9
    assert keys[0][0] == keys[8][0] and keys[0][1] != keys[8][1]


def test_same_directory_name(tmp_path):
    dirs = [_run(tmp_path / p / "r", [{"step": 1, "loss": 1.0}]) for p in ("x", "y")]
    assert labels(dirs) == ["r", "r (2)"]
    assert "<td>r (2)</td>" in runs_html(dirs)
