"""A copy of a run's checkpoints on object storage, under `cluster.checkpoint_url`.

Files go to `<url>/<run.name>/` through fsspec: the record files a resume needs, then the
checkpoint. s3:// needs the s3fs package and gs:// needs gcsfs; those packages find the
credentials. An upload leaves the files under the run dir as they are; `--resume` downloads them
when the copy there has a later checkpoint.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

RECORDS = ("config.yaml", "steps.jsonl", "eval.jsonl", "samples.jsonl", "control.jsonl",
           "logged_steps.json", "wandb_id.txt", "mlflow_id.txt", "swanlab_id.txt")
PACKAGES = {"s3": "s3fs", "s3a": "s3fs", "gs": "gcsfs", "gcs": "gcsfs"}
_CHECKPOINT = re.compile(r"step_(\d{8,})\.pt")


class RemoteRun:
    """The folder of one run under `url`; `keep` checkpoints stay in it."""

    def __init__(self, url: str, name: str, keep: int = 1) -> None:
        if "://" not in url:
            raise ValueError(f"cluster.checkpoint_url needs an address like s3://bucket/runs, "
                             f"not {url!r}")
        import fsspec

        try:
            self.fs, root = fsspec.core.url_to_fs(url)
        except ImportError as exc:
            package = PACKAGES.get(url.split("://")[0])
            if package is None:
                raise
            raise ImportError(f"cluster.checkpoint_url {url} needs the {package} package: "
                              f"pip install {package}") from exc
        self.url = f"{url.rstrip('/')}/{name}"
        self.path = f"{root.rstrip('/')}/{name}"
        self.keep = keep

    def steps(self) -> list[int]:
        """The steps that have a checkpoint there, oldest first."""
        self.fs.invalidate_cache()  # a listing kept from before would miss new files
        try:
            names = self.fs.ls(f"{self.path}/checkpoints", detail=False)
        except FileNotFoundError:
            return []
        found = (_CHECKPOINT.fullmatch(n.rsplit("/", 1)[-1]) for n in names)
        return sorted(int(m.group(1)) for m in found if m)

    def fetch(self, run_dir) -> None:
        """If there are checkpoints there with a higher step than the newest one under `run_dir`
        (or it has none), download all of them and the record files. Else change nothing."""
        run_dir = Path(run_dir)
        local = (_CHECKPOINT.fullmatch(p.name) for p in (run_dir / "checkpoints").glob("*.pt"))
        newest = max((int(m.group(1)) for m in local if m), default=-1)
        newer = [s for s in self.steps() if s > newest]
        if not newer:
            return
        (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        # records first: if this stops half way, the next fetch still sees a higher step there
        for name in RECORDS:
            try:
                self._download(f"{self.path}/{name}", run_dir / name)
            except FileNotFoundError:  # not every run writes every record file
                pass
        for step in newer:  # all of them: a damaged file falls back to the one before
            name = f"step_{step:08d}.pt"
            self._download(f"{self.path}/checkpoints/{name}", run_dir / "checkpoints" / name)

    def _download(self, source: str, path: Path) -> None:
        """Write the file under a temporary name, then rename it, so `path` is never half."""
        tmp = path.with_name(f"{path.name}.tmp")
        self.fs.get_file(source, str(tmp))
        os.replace(tmp, path)

    def upload(self, run_dir, path: Path) -> None:
        """Copy the record files, then the checkpoint `path`, then drop older checkpoints."""
        # records first: a checkpoint that can be seen there has its records
        for name in RECORDS:
            record = Path(run_dir) / name
            if record.exists():
                self.fs.pipe_file(f"{self.path}/{name}", record.read_bytes())
        self.fs.put_file(str(path), f"{self.path}/checkpoints/{path.name}")
        # as on disk, only checkpoints older than this one are dropped
        step = int(_CHECKPOINT.fullmatch(path.name).group(1))
        older = [s for s in self.steps() if s < step]
        for old in older[: max(len(older) - (self.keep - 1), 0)]:
            self.fs.rm_file(f"{self.path}/checkpoints/step_{old:08d}.pt")
