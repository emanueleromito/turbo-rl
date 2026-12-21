import json
import sys

from typer.testing import CliRunner

from turbo_rl.cli import app

runner = CliRunner()


def _run(tmp_path, code, name="r"):
    return runner.invoke(
        app,
        ["profile", "--name", name, "--output-dir", str(tmp_path), "--",
         sys.executable, "-c", code],
    )


def test_profile_end_to_end(tmp_path):
    res = _run(tmp_path, "import time; time.sleep(0.2)")
    assert res.exit_code == 0
    assert (tmp_path / "r" / "gpu.jsonl").exists()
    s = json.loads((tmp_path / "r" / "summary.json").read_text())
    assert s["source"] == "nvml_only"
    assert s["exit_code"] == 0
    assert s["wall_clock_s"] >= 0.2
    assert s["command"][0] == sys.executable
    assert "package_versions" in s


def test_profile_propagates_exit_code(tmp_path):
    res = _run(tmp_path, "import sys; sys.exit(3)")
    assert res.exit_code == 3
    s = json.loads((tmp_path / "r" / "summary.json").read_text())
    assert s["exit_code"] == 3


def test_train_needs_a_config(tmp_path):
    assert runner.invoke(app, ["train", str(tmp_path / "missing.yaml")]).exit_code != 0
