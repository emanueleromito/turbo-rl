"""Checkpoint copies under `cluster.checkpoint_url`, on fsspec's memory:// filesystem."""

import shutil
import sys
import uuid

import fsspec
import pytest

from test_controller import _config, _edit, _lines
from turbo_rl.cluster.checkpoint import Checkpointer, load_checkpoint, save_checkpoint
from turbo_rl.cluster.remote import RECORDS, RemoteRun
from turbo_rl.config import Config, load_config
from turbo_rl.controller import check_implemented, train


@pytest.fixture
def url():
    """An address of its own: the memory filesystem is shared by the whole process."""
    root = f"/{uuid.uuid4().hex}"
    yield f"memory://{root[1:]}/runs"
    fs = fsspec.filesystem("memory")
    if fs.exists(root):
        fs.rm(root, recursive=True)


def _remote_files(url, name):
    fs, root = fsspec.core.url_to_fs(url)
    return {p.split(f"/{name}/", 1)[1]: fs.cat_file(p) for p in fs.find(f"{root}/{name}")}


@pytest.mark.parametrize("background", [False, True])
def test_a_run_is_copied_and_its_address_is_not_reused(tmp_path, model_dir, url, background):
    cluster = {"checkpoint_url": url, "checkpoint_every_steps": 1, "keep_checkpoints": 2,
               "async_checkpoint": background}
    path = _edit(_config(tmp_path, model_dir), "copied", cluster=cluster)
    run = train(load_config(path))
    files = _remote_files(url, "copied")
    local = sorted((run / "checkpoints").glob("step_*.pt"))
    assert [p.name for p in local] == ["step_00000002.pt", "step_00000003.pt"]
    checkpoints = {k: v for k, v in files.items() if k.startswith("checkpoints/")}
    assert checkpoints == {f"checkpoints/{p.name}": p.read_bytes() for p in local}
    records = {n for n in RECORDS if (run / n).exists()}
    assert {"config.yaml", "steps.jsonl", "eval.jsonl"} <= records
    assert set(files) - set(checkpoints) == records
    # the last step's records are written before its checkpoint
    assert files["steps.jsonl"] == (run / "steps.jsonl").read_bytes()

    steps = (run / "steps.jsonl").read_bytes()
    with pytest.raises(FileExistsError, match=url):
        train(load_config(path))
    assert _remote_files(url, "copied") == files
    assert (run / "steps.jsonl").read_bytes() == steps  # nothing local changed either


def test_a_failed_upload_only_warns(tmp_path, url, monkeypatch):
    remote = RemoteRun(url, "run")

    def fail(*a, **k):
        raise OSError("no network")

    monkeypatch.setattr(remote, "upload", fail)
    for background in (False, True):
        ckpt = Checkpointer(tmp_path, background=background, remote=remote)
        with pytest.warns(UserWarning, match="could not copy step_00000001.pt.*no network"):
            ckpt.save(1, {"step": 1})
            ckpt.close()
    assert (tmp_path / "checkpoints" / "step_00000001.pt").exists()


def test_newer_and_other_files_are_left(tmp_path, url):
    remote = RemoteRun(url, "run", keep=1)
    assert remote.steps() == []
    remote.fs.pipe_file(f"{remote.path}/checkpoints/notes.pt", b"x")
    for step in (5, 3, 4):
        path = tmp_path / f"step_{step:08d}.pt"
        path.write_bytes(b"x")
        remote.upload(tmp_path, path)
    assert remote.steps() == [4, 5]  # as on disk, an upload drops only older checkpoints
    assert "checkpoints/notes.pt" in _remote_files(url, "run")


@pytest.mark.parametrize("auto", [False, True])
def test_resume_on_an_empty_disk(tmp_path, model_dir, url, monkeypatch, auto):
    from turbo_rl import controller

    base = _config(tmp_path, model_dir)
    keys = {"run": {"steps": 5},
            "cluster": {"checkpoint_url": url, "checkpoint_every_steps": 2}}

    def score(pool, guards, group):  # the tiny model never earns a real reward
        for r in group:
            r.reward = float(r.token_ids[0] % 2)

    monkeypatch.setattr(controller, "score_group", score)
    whole = train(load_config(_edit(base, "whole", **keys)))
    cut = _edit(base, "cut", **keys)
    run = tmp_path / "runs" / "cut"
    run_step = controller.StrictScheduler.run_step

    async def killed(self, step, rec):
        if step == 4:
            raise RuntimeError("killed")
        return await run_step(self, step, rec)

    monkeypatch.setattr(controller.StrictScheduler, "run_step", killed)
    with pytest.raises(RuntimeError, match="killed"):
        train(load_config(cut))
    monkeypatch.setattr(controller.StrictScheduler, "run_step", run_step)
    shutil.rmtree(run)
    resume = "auto" if auto else run
    assert train(load_config(cut), resume=resume).resolve() == run.resolve()

    after, full = _lines(run / "steps.jsonl"), _lines(whole / "steps.jsonl")
    assert [s["step"] for s in after] == [1, 2, 3, 4, 5]
    same = ("prompts", "reward_mean", "loss", "weight_version")
    assert [[s[k] for k in same] for s in after] == [[s[k] for k in same] for s in full]
    assert _lines(run / "eval.jsonl") == _lines(whole / "eval.jsonl")


def test_fetch_keeps_a_local_run_that_is_as_new(tmp_path, url, monkeypatch):
    remote = RemoteRun(url, "run")
    source = tmp_path / "step_00000003.pt"
    source.write_bytes(b"remote")
    (tmp_path / "steps.jsonl").write_text("remote", encoding="utf-8")
    remote.upload(tmp_path, source)

    def fail(*a, **k):
        raise AssertionError("downloaded")

    monkeypatch.setattr(remote.fs, "get_file", fail)
    for step in (3, 5):
        run = tmp_path / f"local{step}"
        (run / "checkpoints").mkdir(parents=True)
        (run / "checkpoints" / f"step_{step:08d}.pt").write_bytes(b"local")
        (run / "steps.jsonl").write_text("local", encoding="utf-8")
        remote.fetch(run)
        assert (run / "steps.jsonl").read_text(encoding="utf-8") == "local"
        assert [p.read_bytes() for p in (run / "checkpoints").iterdir()] == [b"local"]


def test_fetch_gets_the_newer_files_for_a_damaged_newest_one(tmp_path, url):
    remote = RemoteRun(url, "run", keep=2)
    (tmp_path / "steps.jsonl").write_text("remote", encoding="utf-8")
    for step in (1, 2):
        source = save_checkpoint(tmp_path / "source", step, {"step": step}, keep=2)
        remote.upload(tmp_path, source)
    remote.fs.pipe_file(f"{remote.path}/checkpoints/step_00000002.pt", b"damaged")
    run = tmp_path / "new"
    run.mkdir()
    (run / "steps.jsonl").write_text("local", encoding="utf-8")
    remote.fetch(run)
    assert (run / "steps.jsonl").read_text(encoding="utf-8") == "remote"
    assert sorted(p.name for p in (run / "checkpoints").iterdir()) == [
        "step_00000001.pt", "step_00000002.pt"]
    with pytest.warns(UserWarning, match="skipping checkpoint step_00000002.pt"):
        assert load_checkpoint(run) == {"step": 1}


def test_resume_without_a_checkpoint_or_a_reachable_copy(tmp_path, url, monkeypatch):
    cfg = Config(cluster={"checkpoint_url": url})
    with pytest.raises(FileNotFoundError, match="no checkpoint under"):
        train(cfg, resume=tmp_path / "none")

    def fail(self):
        raise OSError("no network")

    monkeypatch.setattr(RemoteRun, "steps", fail)
    save_checkpoint(tmp_path / "old", 1, {"step": 1, "elapsed_s": 0.0})
    with pytest.raises(OSError, match="no network"):  # the older local state is not used
        train(cfg, resume=tmp_path / "old")


@pytest.mark.parametrize("scheme, package", [("s3", "s3fs"), ("gs", "gcsfs")])
def test_a_missing_package_fails_at_start(monkeypatch, scheme, package):
    monkeypatch.setitem(sys.modules, package, None)  # as if it were not installed
    cfg = Config(cluster={"checkpoint_url": f"{scheme}://bucket/runs"})
    with pytest.raises(ImportError, match=f"pip install {package}"):
        check_implemented(cfg)


def test_without_the_key_fsspec_is_not_needed(monkeypatch):
    monkeypatch.setitem(sys.modules, "fsspec", None)
    check_implemented(Config())


def test_a_path_is_not_an_address():
    with pytest.raises(ValueError, match="needs an address"):
        check_implemented(Config(cluster={"checkpoint_url": "runs/copy"}))
