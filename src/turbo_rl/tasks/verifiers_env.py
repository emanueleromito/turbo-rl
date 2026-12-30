"""Task source over one verifiers environment (Prime Intellect `verifiers`, MIT licence).

Written against verifiers `1f457da17a0408ef062f2c11576e67d2cd66126a` (v0.2.1 plus 6 commits),
the submodule pinned by LumiOpen/prime-rl @ `499fb3dd`. verifiers is an optional import: it is
not a turbo-rl dependency, install it next to turbo-rl to use this source.

The env is loaded with `verifiers.load_environment(env, **args)`. One env is one task.

- Training seed `s` is training row `s % n` of the env's dataset (`get_dataset()`).
- Eval seed `EVAL_SEED_START + k` is row `k` of the eval set: the env's own eval dataset
  (`build_eval_dataset()`), or else the last `holdout` training rows. Training rows whose prompt
  is also in the eval set are dropped, so no eval prompt is ever trained on.
- The prompt is the row's `prompt` messages (verifiers has already put the env's system prompt
  there): an optional system message and one user message. Few-shot or other shapes are refused.
- Score: the env's rubric (`rubric.score_rollout`) on a state built as the env's `init_state`
  does, with the whole reply as one assistant message. Reward functions may be async.

Refused with an error: multi-turn envs (anything but max_turns 1 on a SingleTurnEnv), tool envs,
rubrics with group rewards or own advantages, completion-format envs, and judge rubrics unless
`allow_judge` is set (they call a model for every answer).

The env cannot be pickled and registers signal handlers (main thread only), so the source pickles
as its config and each reward worker loads the env and its rows once, in its main thread. The
reward pool calls `warm()` in every worker when the pool starts, before any answer is timed.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
from typing import Any

from turbo_rl.tasks.base import EVAL_SEED_START, TRAIN_SEED_MAX, Problem

log = logging.getLogger(__name__)

PINNED_SHA = "1f457da17a0408ef062f2c11576e67d2cd66126a"
_ENVS: dict[str, Any] = {}  # loaded envs per process, by env id and args
_LOOP: asyncio.AbstractEventLoop | None = None  # one per process: async clients outlive a call


def _run(coro):
    global _LOOP
    if _LOOP is None or _LOOP.is_closed():
        _LOOP = asyncio.new_event_loop()
    return _LOOP.run_until_complete(coro)


def _vf():
    try:
        import verifiers
    except ImportError as exc:
        raise ImportError(
            "tasks.source verifiers needs the `verifiers` package, which turbo-rl does not "
            f"install. Tested with verifiers {PINNED_SHA[:8]} (the LumiOpen/prime-rl pin); "
            "install it and the env package in the same environment as turbo-rl") from exc
    return verifiers


def _load(env_id: str, args: dict) -> Any:
    key = json.dumps([env_id, args], sort_keys=True, default=str)
    if key not in _ENVS:
        _ENVS[key] = _vf().load_environment(env_id, **args)
    return _ENVS[key]


def _rubrics(rubric) -> list:
    """The rubric and, for a RubricGroup, every rubric inside it."""
    out = [rubric]
    for r in getattr(rubric, "rubrics", None) or []:
        out += _rubrics(r)
    return out


def _judges(vf, rubric) -> list[str]:
    """Class names of judge rubrics: vf.JudgeRubric, or any class named *Judge* (the fork's
    LLMJudgeRubric and RubricJudgeRubric subclass vf.Rubric)."""
    judge_cls = getattr(vf, "JudgeRubric", None)
    out = []
    for r in _rubrics(rubric):
        names = [c.__name__ for c in type(r).__mro__]
        if (judge_cls is not None and isinstance(r, judge_cls)) or any(
                "judge" in n.lower() for n in names):
            out.append(type(r).__name__)
    return out


def check_env(vf, env, env_id: str, allow_judge: bool) -> None:
    """Raise unless turbo-rl can run the env as it is: single turn, no tools, per-answer reward."""
    if not isinstance(env, vf.SingleTurnEnv) or getattr(env, "max_turns", 1) != 1:
        raise NotImplementedError(
            f"verifiers env {env_id!r} ({type(env).__name__}) is multi-turn; turbo-rl runs "
            "single-turn envs only (vf.SingleTurnEnv). See docs/roadmap.md")
    if getattr(env, "tool_defs", None):
        raise NotImplementedError(f"verifiers env {env_id!r} has tools; turbo-rl has no tool calls")
    if getattr(env, "message_type", "chat") != "chat":
        raise NotImplementedError(f"verifiers env {env_id!r} uses the completion format; "
                                  "turbo-rl needs chat messages")
    if env.requires_group_rollouts or env.provides_advantages:
        raise NotImplementedError(
            f"verifiers env {env_id!r} scores whole groups (group reward functions or own "
            "advantages); turbo-rl scores each answer alone")
    judges = _judges(vf, env.rubric)
    if judges and not allow_judge:
        raise ValueError(
            f"verifiers env {env_id!r} uses judge rubrics {judges}: each answer is scored by a "
            "model call, which costs money and makes the judge's outputs part of training. "
            "Set tasks.verifiers.allow_judge: true to use it (see docs/guides/verifiers.md)")


def _messages(prompt) -> list[dict]:
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    out = []
    for m in prompt:
        get = m.get if hasattr(m, "get") else lambda k, m=m: getattr(m, k, None)
        out.append({"role": get("role"), "content": get("content")})
    return out


def _system_user(env_id: str, prompt) -> tuple[str | None, str]:
    msgs = _messages(prompt)
    roles = [m["role"] for m in msgs]
    if roles not in (["user"], ["system", "user"]) or not all(
            isinstance(m["content"], str) for m in msgs):
        raise NotImplementedError(
            f"verifiers env {env_id!r}: a prompt is {roles}; turbo-rl takes an optional system "
            "message and one text user message (no few-shot, no images)")
    return (msgs[0]["content"] if len(msgs) == 2 else None), msgs[-1]["content"]


def _key(prompt) -> str:
    return json.dumps(_messages(prompt), sort_keys=True, ensure_ascii=False)


def _prepare(config) -> tuple[Any, list[dict], list[dict]]:
    """The env, its training rows and its eval rows (see the module docstring)."""
    c = config
    vf = _vf()
    env = _load(c.env, dict(c.args))
    check_env(vf, env, c.env, c.allow_judge)
    train = [dict(r) for r in env.get_dataset()]
    built = env.build_eval_dataset()
    if built is not None:
        evals = [dict(r) for r in built]
    else:
        if not 0 <= c.holdout < len(train):
            raise ValueError(f"tasks.verifiers.holdout {c.holdout}: the env has "
                             f"{len(train)} training rows")
        evals = train[len(train) - c.holdout:] if c.holdout else []
        train = train[:len(train) - c.holdout]
    held = {_key(r["prompt"]) for r in evals}
    kept = [r for r in train if _key(r["prompt"]) not in held]
    if len(kept) < len(train):
        log.warning("verifiers env %r: %d of %d training rows have an eval prompt; dropped",
                    c.env, len(train) - len(kept), len(train))
    if not kept:
        raise ValueError(
            f"verifiers env {c.env!r}: every training row is also in the eval set. Make the "
            "env's eval set smaller (e.g. its num_eval_examples argument)")
    for r in kept[:1] + evals[:1]:  # fail at start on a prompt shape we cannot run
        _system_user(c.env, r["prompt"])
    return env, kept, evals


_PREPARED: dict[str, tuple] = {}  # per process, by config


class VerifiersSource:
    """`tasks.source: verifiers`."""

    takes_truncated = True  # the reward pool also passes whether the reply was cut off

    def __init__(self, config) -> None:
        if not config.env:
            raise ValueError("tasks.source verifiers needs tasks.verifiers.env")
        self.config = config
        self.task = config.task or config.env
        self._prepared()  # load and check now, in the main process

    def __getstate__(self) -> dict:
        return {"config": self.config, "task": self.task}  # the env and rows are reloaded

    def _prepared(self) -> tuple:
        key = self.config.model_dump_json()
        if key not in _PREPARED:
            _PREPARED[key] = _prepare(self.config)
        return _PREPARED[key]

    def warm(self) -> None:
        """Load the env in this process (RewardPool calls it in each worker at start)."""
        self._prepared()

    @property
    def env(self):
        """The loaded environment."""
        return self._prepared()[0]

    @property
    def _train(self) -> list[dict]:
        return self._prepared()[1]

    @property
    def _eval(self) -> list[dict]:
        return self._prepared()[2]

    def __len__(self) -> int:
        return len(self._train)

    @property
    def eval_size(self) -> int:
        """Number of evaluation rows."""
        return len(self._eval)

    def tasks(self) -> list[str]:
        return [self.task]

    def languages(self, task: str) -> list[str]:
        return [self.config.language]

    def _row(self, problem_or_task, seed: int) -> dict:
        task = getattr(problem_or_task, "task", problem_or_task)
        if task != self.task:
            raise KeyError(f"no task {task!r}; the verifiers env is task {self.task!r}")
        if 0 <= seed <= TRAIN_SEED_MAX:
            return self._train[seed % len(self._train)]
        k = seed - EVAL_SEED_START
        if not 0 <= k < len(self._eval):
            raise ValueError(
                f"eval seed {seed}: the eval set of verifiers env {self.config.env!r} has "
                f"{len(self._eval)} rows (lower eval.seeds_per_task, or set "
                "tasks.verifiers.holdout when the env has no eval dataset)")
        return self._eval[k]

    def build(self, task: str, seed: int, language: str, difficulty: int) -> Problem:
        if difficulty != 0:
            raise ValueError("verifiers envs have no difficulty levels (tasks.difficulty: 0)")
        if language != self.config.language:
            raise ValueError(f"verifiers env {self.config.env!r} is in {self.config.language!r}, "
                             f"not {language!r}")
        system, user = _system_user(self.config.env, self._row(task, seed)["prompt"])
        return Problem(task, seed, language, difficulty, user, system)

    def state(self, problem: Problem, answer: str, truncated: bool = False):
        """A vf.State for `answer`, built as Environment.init_state builds it from the row.
        `truncated`: the reply hit the token limit (`state["is_truncated"]`)."""
        vf = _vf()
        from verifiers.types import flatten_task_input
        from verifiers.utils.message_utils import normalize_messages

        row = copy.deepcopy(self._row(problem, problem.seed))
        if isinstance(row.get("info"), str):
            row["info"] = json.loads(row["info"])
        task = flatten_task_input(row)
        st = vf.State(input=task)
        st["task"] = task
        st["prompt"] = normalize_messages(row["prompt"], field_name="input.prompt")
        st["completion"] = normalize_messages([{"role": "assistant", "content": answer}],
                                              field_name="completion")
        st.update(is_completed=True, is_truncated=truncated, stop_condition=None, error=None,
                  trajectory=[], reward=None, advantage=None, metrics=None,
                  tool_defs=[], sampling_args=None)
        return st

    def score(self, problem: Problem, answer: str, truncated: bool = False) -> float:
        st = self.state(problem, answer, truncated)
        _run(self.env.rubric.score_rollout(st))
        return float(st["reward"] or 0.0)
