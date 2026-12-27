"""Task source over rlvr-taskgen (optional dependency, imported on first use).

Problem `seed` s is item 0 of `create_dataset(task, seed=s, size=1)`. Reasoning Gym builds item
`idx` from `Random(seed + idx)`, so this equals item `idx` of the pilot's dataset with seed
`s - idx` (checked against `arm_rows` in tests/test_pilot_order.py). Prompts are as the pilot's
`build_rows(..., system_prompt="auto")`: the answer instruction, in the row's language, is the
system message.

Difficulty 0 is the task's default config. Difficulty k >= 1 is level k - 1 of the task's
Reasoning Gym curriculum (`create_curriculum(task).set_global_level(k - 1)`): the config fields
each curriculum attribute names, as `BaseCurriculum.generate_configuration` sets them with the
default (inclusive) context; every other field keeps its default. Upstream curricula fail at some
levels for some tasks, so the sampler builds one problem per task and difficulty at start.
"""

from __future__ import annotations

import json
from functools import lru_cache

from turbo_rl.tasks.base import Problem


def _rows():
    from rlvr_taskgen_env import rows

    return rows


@lru_cache(maxsize=1024)
def level_config(task: str, difficulty: int) -> str:
    """The create_dataset kwargs of (task, difficulty) as sorted JSON; "{}" at difficulty 0."""
    if difficulty == 0:
        return "{}"
    from reasoning_gym.coaching.attributes import (
        RangeAttributeDefinition,
        ScalarAttributeDefinition,
    )
    from reasoning_gym.coaching.base_curriculum import DefaultCurriculumContext
    from reasoning_gym.factory import CURRICULA, create_curriculum

    if task not in CURRICULA:
        raise ValueError(f"rlvr_taskgen: task {task!r} has no curriculum, only difficulty 0")
    curriculum = create_curriculum(task)
    top = levels(task)
    if not 1 <= difficulty <= top:
        raise ValueError(f"rlvr_taskgen: task {task!r} has difficulties 0..{top}, "
                         f"not {difficulty}")
    curriculum.set_global_level(difficulty - 1)
    ctx, out = DefaultCurriculumContext(), {}
    for attr in curriculum.attributes.values():  # as generate_configuration
        value = ctx.get_attr_value(curriculum, attr)
        if isinstance(attr, RangeAttributeDefinition):
            value = value if isinstance(value, (list, tuple)) else [value]
            out[attr.lower_field_name], out[attr.upper_field_name] = min(value), max(value)
        elif isinstance(attr, ScalarAttributeDefinition):
            out[attr.field_name] = value
    return json.dumps(out, sort_keys=True)


def levels(task: str) -> int:
    """Highest difficulty of a task: its curriculum's level count (0 without a curriculum)."""
    from reasoning_gym.factory import CURRICULA, create_curriculum

    if task not in CURRICULA:
        return 0
    return max(len(a.levels) for a in create_curriculum(task).attributes.values())


class RlvrTaskgenSource:
    def __init__(self, min_level: int = 2) -> None:
        self.min_level = min_level

    def tasks(self) -> list[str]:
        return _rows().default_tasks()

    def languages(self, task: str) -> list[str]:
        return [lang for _, lang, _ in _rows().select([task], "all", self.min_level)]

    def _info(self, problem: Problem) -> dict:
        return {"task": problem.task, "lang": problem.language, "seed": problem.seed,
                "size": 1, "idx": 0, "config": level_config(problem.task, problem.difficulty)}

    def build(self, task: str, seed: int, language: str, difficulty: int) -> Problem:
        rows = _rows()
        entry = rows.entry_for(self._info(Problem(task, seed, language, difficulty, "")))
        system, _ = rows.answer_instruction_for(language, self.min_level)
        return Problem(task, seed, language, difficulty, entry["question"], system)

    def score(self, problem: Problem, answer: str) -> float:
        return _rows().score(answer, self._info(problem))
