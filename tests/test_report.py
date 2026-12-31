import json
import re
import xml.etree.ElementTree as ET
from html import unescape

from typer.testing import CliRunner

from turbo_rl.cli import app
from turbo_rl.report import curve, labels, page, runs_html, sample_html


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


def _spans(html):
    (pre,) = re.findall(r"<pre>\n(.*?)</pre>", html, re.S)
    return re.findall(r"<span([^>]*)>(.*?)</span>", pre, re.S)


def test_sample_tokens_are_escaped_in_order_and_coloured():
    evil = "</span><script>alert(1)</script> \"q\" 'a'"
    texts = ["\n  two  spaces\n", evil, "\r\n\tend"]
    row = {"step": 3, "split": None, "task": evil, "language": "en", "reward": 0.5,
           "tokens": 3, "finish_reason": "length", "text": "".join(texts),
           "token_texts": texts, "logprobs": [-0.001, -5.0, None]}
    out = sample_html(row)
    assert "<script" not in page("t", out) and '"q"' not in out
    spans = _spans(out)
    assert "".join(unescape(t) for _, t in spans) == "".join(texts)
    assert 'class="p0"' in spans[0][0] and 'title="p=0.999"' in spans[0][0]
    assert 'class="p4"' in spans[1][0] and spans[2][0] == ""
    assert "step 3 | training | " in out and "reward 0.5 | 3 tokens | length" in out
    assert "answer cut off (length)" in out and "<details>" in out


def test_samples_without_tokens_and_long_answers():
    evil = "</pre><script>alert(1)</script>\n\"q\""
    out = sample_html({"text": evil, "finish_reason": "stop", "split": "held_out"})
    assert "<script" not in out and unescape(out).count(evil) == 1
    assert "evaluation (held_out) | stop" in out and "cut off" not in out
    assert "<summary>answer</summary>" in sample_html({})
    assert "5 characters left out" in sample_html({"text": "x" * 20005})
    long = sample_html({"token_texts": ["a"] * 4007, "logprobs": [0.0] * 4007})
    assert len(_spans(long)) == 4000 and "7 tokens left out" in long
    wide = sample_html({"token_texts": ["a" * 15000] * 3, "logprobs": [0.0] * 3})
    assert len(_spans(wide)) == 1 and "2 tokens left out" in wide


def test_sample_with_a_character_split_over_tokens():
    row = {"text": "é <b>", "token_texts": ["\ufffd", "\ufffd", " <b>"],
           "logprobs": [-0.1, -0.1, -0.1]}
    out = sample_html(row)
    answer, tokens = re.findall(r"<pre>\n(.*?)</pre>", out, re.S)
    assert unescape(answer) == "é <b>" and "<b>" not in out
    assert tokens.count("<span") == 3
    assert "split over several tokens" in out
    long = sample_html({**row, "text": "é" * 20005})
    assert "5 characters left out" in long
    # a U+FFFD that the answer itself has does not show the text a second time
    same = sample_html({"text": "\ufffd", "token_texts": ["\ufffd"], "logprobs": [-0.1]})
    assert same.count("<pre>") == 1


def test_report_samples(tmp_path):
    run = _run(tmp_path / "a", [])
    rows = [{"step": i, "text": f"answer-{i:02d}"} for i in range(1, 26)]
    text = "".join(json.dumps(r) + "\n" for r in rows) + '{"step": 26, "te'
    (run / "samples.jsonl").write_text(text, encoding="utf-8")
    out = tmp_path / "report.html"

    def report(*args):
        res = CliRunner().invoke(app, ["report", str(run), "--html", str(out), *args])
        assert res.exit_code == 0, res.output
        return out.read_text(encoding="utf-8")

    shown = re.findall(r"answer-(\d\d)", report())
    assert shown == [f"{i:02d}" for i in range(25, 5, -1)]
    assert "Sampled answers: a" in report()
    none = report("--samples", "0")
    assert "Sampled answers" not in none and "answer-" not in none
    (run / "samples.jsonl").unlink()
    assert "Sampled answers" not in report()


def test_same_directory_name(tmp_path):
    dirs = [_run(tmp_path / p / "r", [{"step": 1, "loss": 1.0}]) for p in ("x", "y")]
    assert labels(dirs) == ["r", "r (2)"]
    assert "<td>r (2)</td>" in runs_html(dirs)
