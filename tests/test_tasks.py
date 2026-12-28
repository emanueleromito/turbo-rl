import itertools
import pickle
from pathlib import Path

import pytest

from conftest import write_jsonl
from turbo_rl.config import Config
from turbo_rl.rewards.pool import RewardPool
from turbo_rl.tasks.base import (
    EVAL_SEED_START,
    TRAIN_SEED_MAX,
    Problem,
    TrainSampler,
    check_train,
    eval_seeds,
)
from turbo_rl.tasks.jsonl import JsonlSource
from turbo_rl.tasks.python_source import PythonSource


@pytest.fixture
def source(tmp_path):
    path = write_jsonl(tmp_path / "p.jsonl", ["a", "b", "c"], ["de", "en", "it"],
                       list(range(12)) + eval_seeds(2))
    return JsonlSource(path)


def test_seed_split():
    assert TRAIN_SEED_MAX < EVAL_SEED_START == eval_seeds(1)[0]
    check_train("a", TRAIN_SEED_MAX, [])
    with pytest.raises(ValueError, match="not a training seed"):
        check_train("a", EVAL_SEED_START, [])
    with pytest.raises(ValueError, match="held out"):
        check_train("c", 0, ["c"])


def test_sampler_refuses_held_out(source):
    with pytest.raises(ValueError, match="held out"):
        TrainSampler(source, ["a", "c"], ["all"], 4, 0, ["c"])


def test_sampler_order_and_languages(source):
    rows = list(itertools.islice(TrainSampler(source, ["a", "b"], ["all"], 4, 0, ["c"]), 16))
    first = rows[:8]  # one pass: every (task, i) once, seeds 0..3
    assert sorted((p.task, p.seed) for p in first) == [(t, s) for t in "ab" for s in range(4)]
    assert sorted((p.task, p.seed) for p in rows[8:]) == [(t, s) for t in "ab" for s in range(4, 8)]
    for p in rows:  # round-robin over the sorted languages, offset by the task's position
        assert p.language == ["de", "en", "it"][(p.seed + "ab".index(p.task)) % 3]
    again = list(itertools.islice(TrainSampler(source, ["a", "b"], ["all"], 4, 0, ["c"]), 16))
    assert rows == again


def test_matched_languages_keep_problems(source):
    """Only the language changes between arms: same (task, seed, difficulty) sequence."""
    multi = itertools.islice(TrainSampler(source, ["a", "b"], ["all"], 4, 0, []), 8)
    en = list(itertools.islice(TrainSampler(source, ["a", "b"], ["en"], 4, 0, []), 8))
    assert [(p.task, p.seed, p.difficulty) for p in multi] == [
        (p.task, p.seed, p.difficulty) for p in en]
    assert {p.language for p in en} == {"en"}


def test_jsonl_source(source, tmp_path):
    p = source.build("a", 3, "it", 0)
    assert p.prompt == "[it] a: 3+3=?" and p.system
    assert source.score(p, " 6 ") == 1.0 and source.score(p, "7") == 0.0
    with pytest.raises(KeyError):
        source.build("a", 99, "it", 0)
    dup = tmp_path / "dup.jsonl"
    line = (tmp_path / "p.jsonl").read_text(encoding="utf-8").splitlines()[0]
    dup.write_text(line + "\n" + line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        JsonlSource(dup)


def test_difficulty_per_task(source):
    from turbo_rl.tasks.base import difficulty_of

    assert difficulty_of(2, "a") == 2 and difficulty_of({"a": 1}, "b") == 0
    class Levels:  # task b has difficulty 1 too
        def tasks(self):
            return ["a", "b"]

        def languages(self, task):
            return ["en"]

        def build(self, task, seed, language, difficulty):
            if difficulty > (task == "b"):
                raise KeyError(difficulty)
            return Problem(task, seed, language, difficulty, f"{task}{difficulty}")

    sampler = TrainSampler(Levels(), ["a", "b"], ["all"], 4, 0, [], difficulty={"b": 1})
    rows = list(itertools.islice(sampler, 8))
    assert {(p.task, p.difficulty) for p in rows} == {("a", 0), ("b", 1)}
    plain = list(itertools.islice(TrainSampler(Levels(), ["a", "b"], ["all"], 4, 0, []), 8))
    assert [(p.task, p.seed) for p in rows] == [(p.task, p.seed) for p in plain]
    with pytest.raises(KeyError):  # the JSONL file has no difficulty 1 for task a: fails at start
        TrainSampler(source, ["a"], ["all"], 4, 0, [], difficulty=1)


ARITHMETIC = str(Path(__file__).resolve().parents[1] / "examples" / "arithmetic.py")


def test_python_source():
    src = PythonSource(f"{ARITHMETIC}:Arithmetic", {"digits": 1})
    p = src.build("add", 3, "en", 0)
    assert p == src.build("add", 3, "en", 0) != src.build("add", 4, "en", 0)
    a, b = (int(x) for x in p.prompt.removeprefix("What is ").rstrip("?").split(" + "))
    assert a < 10 and b < 10 and src.languages("add") == ["en"]
    assert src.score(p, f" {a + b} ") == 1.0 and src.score(p, "x") == 0.0
    again = pickle.loads(pickle.dumps(src))
    assert again.args == {"digits": 1} and again.score(p, str(a + b)) == 1.0
    rows = list(itertools.islice(TrainSampler(src, ["add"], ["en"], 4, 0, ["subtract"]), 8))
    assert sorted(p.seed for p in rows) == list(range(8))


def test_python_source_in_reward_workers():
    src = PythonSource(f"{ARITHMETIC}:Arithmetic", {"digits": 1})
    p = src.build("multiply", 5, "en", 0)
    a, b = (int(x) for x in p.prompt.removeprefix("What is ").rstrip("?").split(" * "))
    pool = RewardPool(src, timeout_s=5, workers=1)
    try:
        assert pool.score([(p, f"<answer>{a * b}</answer>"), (p, "<answer>no</answer>")]) == [1, 0]
    finally:
        pool.close()


def test_python_source_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        PythonSource(f"{tmp_path / 'nope.py'}:X")
    with pytest.raises(ValueError, match="no class"):
        PythonSource(f"{ARITHMETIC}:Nope")
    half = tmp_path / "half.py"
    half.write_text("class Half:\n    def tasks(self):\n        return ['a']\n", encoding="utf-8")
    with pytest.raises(TypeError, match="build"):
        PythonSource(f"{half}:Half")
    for bad in ("nope", "file.py:", ":Class"):
        with pytest.raises(ValueError, match="tasks.source"):
            Config.model_validate({"tasks": {"source": bad}})
