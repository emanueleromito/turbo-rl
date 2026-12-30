"""Checkpoint copies under `cluster.checkpoint_url`, on fsspec's memory:// filesystem."""

import sys
import uuid

import fsspec
import pytest

from test_controller import _config, _edit
from turbo_rl.cluster.checkpoint import Checkpointer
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
