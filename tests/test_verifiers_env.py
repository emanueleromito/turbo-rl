"""tasks.source verifiers, on the fake verifiers package in tests/fake_vf (CPU only)."""

import itertools
import pickle
import sys
from pathlib import Path

import pytest

from turbo_rl.config import Config, VerifiersConfig
from turbo_rl.tasks.base import EVAL_SEED_START, TrainSampler, eval_seeds

FAKE = str(Path(__file__).parent / "fake_vf")


def _forget() -> None:
    from turbo_rl.tasks import verifiers_env

    verifiers_env._ENVS.clear()
    verifiers_env._PREPARED.clear()
    for name in list(sys.modules):
        if name == "verifiers" or name.startswith("verifiers.") or name == "vf_fake_env":
            del sys.modules[name]


@pytest.fixture
def fake_vf(monkeypatch):
    _forget()
    monkeypatch.syspath_prepend(FAKE)
    yield
    _forget()


def source(**kw):
    from turbo_rl.tasks.verifiers_env import VerifiersSource

    opts = {k: kw.pop(k) for k in ("holdout", "allow_judge", "language", "task") if k in kw}
    return VerifiersSource(VerifiersConfig(env="vf-fake-env", args=kw, **opts))


def test_build_and_score(fake_vf):
    src = source()
    assert src.tasks() == ["vf-fake-env"] and src.languages("vf-fake-env") == ["en"]
    assert (len(src), src.eval_size) == (20, 5)
    p = src.build("vf-fake-env", 3, "en", 0)
    assert p.system == "Answer with the number only." and p.prompt == "What is 3 + 4?"
    assert src.build("vf-fake-env", 23, "en", 0).prompt == p.prompt  # seed % rows
    assert src.score(p, "7") == 1.0 and src.score(p, " 7 \n") == 1.0
    assert src.score(p, "8") == 0.0
    e = src.build("vf-fake-env", EVAL_SEED_START + 2, "en", 0)
    assert e.prompt == "What is 1002 + 1003?" and src.score(e, "2005") == 1.0
    with pytest.raises(ValueError, match="eval set .* has 5 rows"):
        src.build("vf-fake-env", EVAL_SEED_START + 5, "en", 0)
    with pytest.raises(ValueError, match="difficulty"):
        src.build("vf-fake-env", 3, "en", 1)
    with pytest.raises(ValueError, match="'en', not 'it'"):
        src.build("vf-fake-env", 3, "it", 0)


def test_task_name_language_and_question_rows(fake_vf):
    src = source(task="sums", language="it", question=True)
    p = src.build("sums", 0, "it", 0)
    assert (p.task, p.system, p.prompt) == ("sums", "Answer with the number only.",
                                            "What is 0 + 1?")
    assert src.score(p, "1") == 1.0
    with pytest.raises(KeyError):
        src.build("vf-fake-env", 0, "it", 0)


def test_eval_rows_never_trained(fake_vf):
    src = source(eval_overlap=3)
    assert (len(src), src.eval_size) == (17, 5)
    train = {src.build("vf-fake-env", s, "en", 0).prompt for s in range(17)}
    evals = {src.build("vf-fake-env", s, "en", 0).prompt for s in eval_seeds(5)}
    assert not train & evals and len(train) == 17
    _forget()
    with pytest.raises(ValueError, match="every training row is also in the eval set"):
        source(num_train=3, num_eval=3, eval_overlap=3)


def test_holdout_without_eval_dataset(fake_vf):
    src = source(num_eval=0, holdout=4)
    assert (len(src), src.eval_size) == (16, 4)
    assert src.build("vf-fake-env", EVAL_SEED_START, "en", 0).prompt == "What is 16 + 17?"
    none = source(num_eval=0)
    assert none.eval_size == 0
    with pytest.raises(ValueError, match="tasks.verifiers.holdout"):
        none.build("vf-fake-env", EVAL_SEED_START, "en", 0)
    with pytest.raises(ValueError, match="holdout 20"):
        source(num_eval=0, holdout=20)


@pytest.mark.parametrize("args, match", [
    ({"kind": "multi"}, "multi-turn"),
    ({"kind": "tools"}, "has tools"),
    ({"kind": "group"}, "scores whole groups"),
    ({"few_shot": True, "question": True}, "no few-shot"),
])
def test_refused(fake_vf, args, match):
    with pytest.raises(NotImplementedError, match=match):
        source(**args)


def test_judge_needs_flag(fake_vf):
    with pytest.raises(ValueError, match="judge rubrics \\['JudgeRubric'\\].*allow_judge"):
        source(judge=True)
    src = source(judge=True, allow_judge=True)  # the fake judge rubric has no reward function
    assert src.tasks() == ["vf-fake-env"]


def test_judge_by_name(fake_vf):
    import verifiers as vf

    from turbo_rl.tasks.verifiers_env import _judges

    class LLMJudgeRubric(vf.Rubric):  # as in the fork's rubric_judge_env
        pass

    assert _judges(vf, vf.RubricGroup(rubrics=[vf.Rubric(), LLMJudgeRubric()])) == [
        "LLMJudgeRubric"]
    assert _judges(vf, vf.Rubric()) == []


def test_pickles_as_config(fake_vf):
    src = source(eval_overlap=2)
    blob = pickle.dumps(src)
    assert len(blob) < 2000  # the rows and the env are not in it
    _forget()
    again = pickle.loads(blob)
    p = again.build("vf-fake-env", 5, "en", 0)
    assert p == src.build("vf-fake-env", 5, "en", 0) and again.score(p, "15") == 1.0


def test_reward_pool_workers(fake_vf, monkeypatch):
    from turbo_rl.rewards.pool import RewardPool

    monkeypatch.setenv("PYTHONPATH", FAKE)  # spawn workers import the fake env too
    src = source()
    p = src.build("vf-fake-env", 4, "en", 0)
    pool = RewardPool(src, timeout_s=30, tag_only=False, workers=2)
    try:
        assert pool.score([(p, "9"), (p, "10"), (p, "<answer>9</answer>")]) == [1.0, 0.0, 0.0]
        assert (pool.timeouts, pool.errors) == (0, 0)
    finally:
        pool.close()


def test_env_told_when_reply_was_cut_off(fake_vf, monkeypatch):
    from turbo_rl.rewards.pool import RewardPool

    monkeypatch.setenv("PYTHONPATH", FAKE)
    src = source(zero_cut_off=True)
    p = src.build("vf-fake-env", 4, "en", 0)
    assert src.score(p, "9") == 1.0 and src.score(p, "9", True) == 0.0
    pool = RewardPool(src, timeout_s=30, tag_only=False, workers=1)
    try:
        assert pool.score([(p, "9"), (p, "9", False), (p, "9", True)]) == [1.0, 1.0, 0.0]
        assert (pool.timeouts, pool.errors) == (0, 0)
    finally:
        pool.close()


def test_training_and_eval_pass_the_cut_off_flag():
    import asyncio
    from types import SimpleNamespace

    from turbo_rl.engine.base import Rollout
    from turbo_rl.eval import evaluate
    from turbo_rl.rewards.pool import score_group
    from turbo_rl.tasks.base import Problem

    p = Problem("t", 0, "en", 0, "q")
    group = [Rollout(p, 0, [1], [0.0], "a", 0, reason) for reason in ("stop", "length")]
    seen = []

    class RecordingPool:
        def score(self, items, source=None):
            seen.append([item[2] for item in items])
            return [0.0] * len(items)

    class Engine:
        def __init__(self):
            self.answers = iter(group)

        async def generate(self, *args, **kwargs):
            return [next(self.answers)]

    score_group(RecordingPool(), [], group)
    cfg = SimpleNamespace(eval=SimpleNamespace(max_new_tokens=1))
    cfg.rollout = SimpleNamespace(max_new_tokens=1)
    asyncio.run(evaluate(cfg, Engine(), RecordingPool(), [("train_tasks", None, [p, p])], 0))
    assert seen == [[False, True], [False, True]]


def test_source_without_takes_truncated():
    from turbo_rl.rewards.pool import score_text

    class TwoArguments:
        def score(self, problem, answer):
            return 1.0

    assert score_text(TwoArguments(), None, "a", False, True) == 1.0


def test_sampler_and_config(fake_vf):
    from turbo_rl.controller import make_source

    with pytest.raises(ValueError, match="remove the reward guards"):
        Config.model_validate({"tasks": {"source": "verifiers"}})
    cfg = Config.model_validate({
        "tasks": {"source": "verifiers", "languages": ["en"], "items_per_task": 8,
                  "verifiers": {"env": "vf-fake-env", "args": {"num_train": 6}}},
        "rewards": {"guards": ["drop_truncated"]}})
    src = make_source(cfg)
    rows = list(itertools.islice(TrainSampler(src, src.tasks(), ["en"], 8, 0, []), 8))
    assert {p.prompt for p in rows} == {f"What is {i} + {i + 1}?" for i in range(6)}
    with pytest.raises(ValueError, match="needs tasks.verifiers.env"):
        make_source(Config.model_validate({"tasks": {"source": "verifiers"},
                                           "rewards": {"guards": []}}))


def test_missing_verifiers(monkeypatch):
    _forget()
    monkeypatch.setitem(sys.modules, "verifiers", None)  # import verifiers raises ImportError
    with pytest.raises(ImportError, match="needs the `verifiers` package"):
        source()
