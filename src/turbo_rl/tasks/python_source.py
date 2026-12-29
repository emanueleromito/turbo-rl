"""Task source from the user's own Python class: `tasks.source: "my_tasks.py:MyTasks"`, or
`"package.module:MyTasks"`. The class is built with `tasks.args` and needs

    tasks() -> list[str]
    build(task, seed, language, difficulty) -> Problem   # same arguments, same problem
    score(problem, answer) -> float

and may have `languages(task) -> list[str]` (default ["en"]) and `warm()`, called once in each
reward worker before any answer is timed. `examples/arithmetic.py` is a full example.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

from turbo_rl.tasks.base import Problem


@lru_cache(maxsize=None)  # reward workers unpickle the source with every answer: load it once
def _load(spec: str, args: str):
    where, name = spec.rsplit(":", 1)
    if where.endswith(".py"):
        path = Path(where).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"tasks.source: no file {path}")
        module_spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(where)
    if not hasattr(module, name):
        raise ValueError(f"tasks.source: {where} has no class {name!r}")
    source = getattr(module, name)(**json.loads(args))
    missing = [m for m in ("tasks", "build", "score") if not callable(getattr(source, m, None))]
    if missing:
        raise TypeError(f"tasks.source: {name} needs the methods {missing}")
    return source


class PythonSource:
    """Loads your class and passes every call on to it."""

    def __init__(self, spec: str, args: dict | None = None) -> None:
        self.spec, self.args = spec, args or {}
        self._source = _load(spec, json.dumps(self.args, sort_keys=True))

    def __reduce__(self):  # a class loaded from a file cannot be pickled by name
        return PythonSource, (self.spec, self.args)

    def tasks(self) -> list[str]:
        return self._source.tasks()

    def languages(self, task: str) -> list[str]:
        return self._source.languages(task) if hasattr(self._source, "languages") else ["en"]

    def build(self, task: str, seed: int, language: str, difficulty: int) -> Problem:
        return self._source.build(task, seed, language, difficulty)

    def score(self, problem: Problem, answer: str) -> float:
        return self._source.score(problem, answer)

    def warm(self) -> None:
        if hasattr(self._source, "warm"):
            self._source.warm()
