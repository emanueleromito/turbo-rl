"""Task source over a fixed JSONL file, one problem per line:

    {"task": str, "seed": int, "language": str, "prompt": str, "answer": str,
     "difficulty": int (optional, 0), "system": str (optional)}

For training, the file must hold every (task, seed, language) the training sampler asks for.
Score: 1.0 if the answer equals the gold answer after stripping spaces at both ends, else 0.0.
"""

from __future__ import annotations

import json
from pathlib import Path

from turbo_rl.tasks.base import Problem


class JsonlSource:
    """`tasks.source: jsonl`."""

    def __init__(self, path: str | Path) -> None:
        self._rows: dict[tuple, dict] = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                key = (r["task"], int(r["seed"]), r["language"], int(r.get("difficulty", 0)))
                if key in self._rows:
                    raise ValueError(f"{path}: duplicate problem {key}")
                self._rows[key] = r

    def tasks(self) -> list[str]:
        return sorted({k[0] for k in self._rows})

    def languages(self, task: str) -> list[str]:
        return sorted({k[2] for k in self._rows if k[0] == task})

    def problems(self) -> list[Problem]:
        """Every problem in the file."""
        return [self.build(*k) for k in sorted(self._rows)]

    def build(self, task: str, seed: int, language: str, difficulty: int) -> Problem:
        r = self._rows.get((task, seed, language, difficulty))
        if r is None:
            raise KeyError(f"no problem {(task, seed, language, difficulty)} in the JSONL file")
        return Problem(task, seed, language, difficulty, r["prompt"], r.get("system"))

    def score(self, problem: Problem, answer: str) -> float:
        key = (problem.task, problem.seed, problem.language, problem.difficulty)
        return float(answer.strip() == str(self._rows[key]["answer"]).strip())
