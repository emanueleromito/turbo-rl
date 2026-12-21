import itertools

import pytest

from conftest import write_jsonl
from turbo_rl.tasks.base import (
    EVAL_SEED_START,
    TRAIN_SEED_MAX,
    TrainSampler,
    check_train,
    eval_seeds,
)
from turbo_rl.tasks.jsonl import JsonlSource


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
