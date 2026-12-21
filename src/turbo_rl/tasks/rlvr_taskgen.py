"""Task source over rlvr-taskgen (optional dependency, imported on first use).

Problem `seed` s is item 0 of `create_dataset(task, seed=s, size=1)`. Reasoning Gym builds item
`idx` from `Random(seed + idx)`, so this equals item `idx` of the pilot's dataset with seed
`s - idx` (checked against `arm_rows` in tests/test_pilot_order.py). Prompts are as the pilot's
`build_rows(..., system_prompt="auto")`: the answer instruction, in the row's language, is the
system message.
"""

from __future__ import annotations

from turbo_rl.tasks.base import Problem


def _rows():
    from rlvr_taskgen_env import rows

    return rows


class RlvrTaskgenSource:
    def __init__(self, min_level: int = 2) -> None:
        self.min_level = min_level

    def tasks(self) -> list[str]:
        return _rows().default_tasks()

    def languages(self, task: str) -> list[str]:
        return [lang for _, lang, _ in _rows().select([task], "all", self.min_level)]

    def _info(self, problem: Problem) -> dict:
        return {"task": problem.task, "lang": problem.language, "seed": problem.seed,
                "size": 1, "idx": 0, "config": "{}"}

    def build(self, task: str, seed: int, language: str, difficulty: int) -> Problem:
        if difficulty != 0:
            raise ValueError("rlvr_taskgen: only difficulty 0 (the task's default config)")
        rows = _rows()
        entry = rows.entry_for(self._info(Problem(task, seed, language, 0, "")))
        system, _ = rows.answer_instruction_for(language, self.min_level)
        return Problem(task, seed, language, 0, entry["question"], system)

    def score(self, problem: Problem, answer: str) -> float:
        return _rows().score(answer, self._info(problem))
