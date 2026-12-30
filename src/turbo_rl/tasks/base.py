from __future__ import annotations

import operator
import random
from dataclasses import dataclass
from typing import Protocol

TRAIN_SEED_MAX = 999_999_999
EVAL_SEED_START = 1_000_000_000


@dataclass(frozen=True)
class Problem:
    """One problem to answer. `build` returns it, `score` gets it back.

    - `task`, `seed`, `language`, `difficulty`: the arguments of `build`. Together they name the
      problem.
    - `prompt`: the user message.
    - `system`: the system message, or None.

    `task`, `language`, `prompt` and `system` are plain text, `seed` and `difficulty` whole
    numbers. `str` subclasses such as NumPy's `str_` become `str`, and integer types such as
    NumPy's `int64` become `int`, so that checkpoints stay loadable. Any other type raises
    TypeError.
    """

    task: str
    seed: int
    language: str
    difficulty: int
    prompt: str
    system: str | None = None  # system message, if the task source has one

    def __post_init__(self) -> None:
        for name in ("task", "language", "prompt", "system"):
            value = getattr(self, name)
            if name == "system" and value is None:
                continue
            if not isinstance(value, str):
                raise TypeError(f"Problem.{name} must be a str, got {type(value).__name__}")
            # str.__str__, not str(): a subclass may override __str__
            object.__setattr__(self, name, str.__str__(value))
        for name in ("seed", "difficulty"):
            value = getattr(self, name)
            try:
                number = operator.index(value)
            except TypeError:
                raise TypeError(
                    f"Problem.{name} must be an int, got {type(value).__name__}") from None
            object.__setattr__(self, name, number)


class TaskSource(Protocol):
    """What a task class must have. See `examples/arithmetic.py` for a full one."""

    def tasks(self) -> list[str]:
        """The names of all tasks."""
        ...

    def languages(self, task: str) -> list[str]:
        """The languages a task has. Optional in your own class: `["en"]` if missing."""
        ...

    def build(self, task: str, seed: int, language: str, difficulty: int) -> Problem:
        """The problem for these arguments. The same arguments must always give the same problem."""
        ...

    def score(self, problem: Problem, answer: str) -> float:
        """The score of an answer, usually 0 to 1. `answer` is the text inside the last answer tag
        when the `answer_tag` guard is on, else the whole reply."""
        ...


def check_train(task: str, seed: int, held_out: list[str]) -> None:
    """Raise unless (task, seed) may be used for training."""
    if task in held_out:
        raise ValueError(f"task {task!r} is held out: never used for training, in any language")
    if not 0 <= seed <= TRAIN_SEED_MAX:
        raise ValueError(f"seed {seed} is not a training seed (0..{TRAIN_SEED_MAX})")


def eval_seeds(n: int) -> list[int]:
    """The first `n` evaluation seeds."""
    return [EVAL_SEED_START + k for k in range(n)]


def difficulty_of(difficulty: int | dict[str, int], task: str) -> int:
    """A task's difficulty: one for all tasks, or per task (tasks not named get 0)."""
    return difficulty.get(task, 0) if isinstance(difficulty, dict) else difficulty


def task_languages(source: TaskSource, task: str, languages: list[str]) -> list[str]:
    """The configured languages the task has, sorted; `[all]` means every one it has."""
    have = source.languages(task)
    ls = sorted(have if languages == ["all"] else set(have) & set(languages))
    if not ls:
        raise ValueError(f"task {task!r} has none of the languages {languages}")
    return ls


class TrainSampler:
    """Training problems in a fixed order.

    Pass `e` covers `items` problems per task: seeds `seed + e*items + i`, the (task, i) keys
    shuffled with `Random(seed + e)`, and the language of (task, i) is the task's languages in
    sorted order, round-robin over i with an offset of the task's position. The (task, seed,
    difficulty) sequence depends on `seed`, `tasks` and `items` only, never on the languages.

    `difficulty` is one for every task or a dict per task (see `difficulty_of`). One problem per
    task is built at start, so a difficulty the source cannot build fails before the run.

    With a `selector`, each problem of that order is kept with its bucket's weight as probability
    and passed over otherwise. The draw depends on `seed` and the position only, so the position
    is the whole state (the selector saves its own). `iter()` starts from the beginning, or from
    the loaded position; `state_dict()` follows the iterator used last. A selector with
    `difficulty(task)` (the curriculum) also sets each task's difficulty; seeds are unchanged.
    """

    def __init__(self, source: TaskSource, tasks: list[str], languages: list[str],
                 items: int, seed: int, held_out: list[str], selector=None,
                 difficulty: int | dict[str, int] = 0) -> None:
        for t in tasks:
            check_train(t, seed, held_out)
        self.source, self.tasks, self.items, self.seed = source, tasks, items, seed
        self.held_out, self.selector = held_out, selector
        self._start = self._position = 0
        self.langs = {t: task_languages(source, t, languages) for t in tasks}
        self.difficulty = {t: difficulty_of(difficulty, t) for t in tasks}
        for t, d in self.difficulty.items():
            if d:
                source.build(t, seed, self.langs[t][0], d)
        if hasattr(selector, "bind"):
            selector.bind(self.langs, self.difficulty, self._can_build)

    def _can_build(self, task: str, difficulty: int) -> bool:
        try:
            self.source.build(task, self.seed, self.langs[task][0], difficulty)
        except (ValueError, KeyError):  # the source has no such difficulty
            return False
        return True

    def state_dict(self) -> dict:
        """The position in the training order, for a checkpoint."""
        return {"position": self._position}

    def load_state_dict(self, state: dict) -> None:
        """Go on from a saved position."""
        self._start = self._position = state["position"]

    def __iter__(self):
        self._position = self._start
        return self._problems(self._start)

    def _keep(self, position: int, bucket: tuple) -> bool:
        if self.selector is None:
            return True
        draw = random.Random(f"{self.seed}:{position}").random()
        return draw < self.selector.weight(bucket)

    def _difficulty(self, task: str) -> int:
        if hasattr(self.selector, "difficulty"):
            return self.selector.difficulty(task)
        return self.difficulty[task]

    def _problems(self, start: int):
        size = len(self.tasks) * self.items
        e, skip = divmod(start, size)
        while True:
            keys = [(t, i) for t in self.tasks for i in range(self.items)]
            random.Random(self.seed + e).shuffle(keys)
            for k in range(skip, size):
                t, i = keys[k]
                g = e * self.items + i
                seed = self.seed + g
                check_train(t, seed, self.held_out)
                ls = self.langs[t]
                lang = ls[(g + self.tasks.index(t)) % len(ls)]
                position = e * size + k
                d = self._difficulty(t)
                if self._keep(position, (t, d, lang)):
                    self._position = position + 1
                    yield self.source.build(t, seed, lang, d)
            e, skip = e + 1, 0
