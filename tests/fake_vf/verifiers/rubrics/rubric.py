import inspect
from collections.abc import Mapping
from typing import get_origin

from verifiers.parsers.parser import Parser
from verifiers.utils.async_utils import maybe_await

TASK_INPUT_FIELDS = {"prompt", "answer", "info", "example_id"}


class Rubric:
    def __init__(self, funcs=None, weights=None, parser=None):
        self.funcs = funcs or []
        self.weights = weights or [1.0] * len(self.funcs)
        self.parser = parser or Parser()
        self.class_objects = {"parser": self.parser}

    def add_reward_func(self, func, weight: float = 1.0):
        self.funcs.append(func)
        self.weights.append(weight)

    def add_metric(self, func, weight: float = 0.0):
        self.add_reward_func(func, weight)

    def _is_group_func(self, func) -> bool:
        sig = inspect.signature(func)
        group = {"states", "prompts", "completions", "answers", "tasks", "infos"}
        ret = sig.return_annotation
        return bool(set(sig.parameters) & group) or ret is list or get_origin(ret) is list

    @property
    def has_group_rewards(self) -> bool:
        return any(self._is_group_func(f) for f in self.funcs)

    @property
    def has_advantages(self) -> bool:
        return False

    def score_objects(self, state):
        task = state.get("task") if "task" in state else None
        objects = {}
        input_data = state.get("input")
        if isinstance(input_data, Mapping):
            objects.update({k: v for k, v in input_data.items() if k not in TASK_INPUT_FIELDS})
        objects.update({"prompt": state["prompt"], "completion": state["completion"],
                        "answer": state.get("answer", ""), "state": state,
                        "info": state.get("info", {}), **self.class_objects})
        objects["task"] = task
        return objects

    async def _call_individual_reward_func(self, func, state) -> float:
        sig = inspect.signature(func)
        merged = self.score_objects(state)
        if not any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
            merged = {k: v for k, v in merged.items() if k in sig.parameters}
        try:
            return float(await maybe_await(func, **merged))
        except Exception:
            return 0.0

    async def score_rollout(self, state):
        funcs = [(f, w) for f, w in zip(self.funcs, self.weights) if not self._is_group_func(f)]
        assert funcs and not self.has_group_rewards
        scores = [await self._call_individual_reward_func(f, state) for f, _ in funcs]
        state["reward"] = sum(s * w for s, (_, w) in zip(scores, funcs))
        state["metrics"] = {f.__name__: s for s, (f, _) in zip(scores, funcs)}
