"""An example of your own tasks: sums and products, made on the fly.

    tasks: {source: "examples/arithmetic.py:Arithmetic"}

Copy this file and change `build` and `score`. The same arguments must always give the same problem.
"""

import random

from turbo_rl.tasks.base import Problem

SYSTEM = "Think step by step, then give the result in <answer></answer>."


class Arithmetic:
    def __init__(self, digits: int = 2) -> None:  # set with `tasks.args: {digits: 3}`
        self.digits = digits

    def tasks(self) -> list[str]:
        return ["add", "subtract", "multiply"]

    def _numbers(self, task: str, seed: int, difficulty: int) -> tuple[int, int]:
        rng = random.Random(f"{task}:{seed}:{difficulty}")
        top = 10 ** (self.digits + difficulty) - 1
        return rng.randint(1, top), rng.randint(1, top)

    def build(self, task: str, seed: int, language: str, difficulty: int) -> Problem:
        a, b = self._numbers(task, seed, difficulty)
        sign = {"add": "+", "subtract": "-", "multiply": "*"}[task]
        return Problem(task, seed, language, difficulty, f"What is {a} {sign} {b}?", SYSTEM)

    def score(self, problem: Problem, answer: str) -> float:
        a, b = self._numbers(problem.task, problem.seed, problem.difficulty)
        gold = {"add": a + b, "subtract": a - b, "multiply": a * b}[problem.task]
        return float(answer.strip() == str(gold))
