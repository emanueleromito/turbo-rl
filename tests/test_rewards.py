import time
import warnings

import pytest

from turbo_rl.config import RewardsConfig
from turbo_rl.engine.base import Rollout
from turbo_rl.rewards.guards import answer_text, apply_guards, make_guards
from turbo_rl.rewards.pool import RewardPool, score_group
from turbo_rl.tasks.base import Problem

P = Problem("t", 0, "en", 0, "q")
WORK = "x" * 50


def _r(text, n_tokens=10, finish="stop"):
    return Rollout(P, 0, [1] * n_tokens, [0.0] * n_tokens, text, 0, finish)


def _paid(text, score=1.0, **kw):
    guards = make_guards(RewardsConfig(), max_new_tokens=512)
    return apply_guards(guards, _r(text, **kw), score)


def test_answer_text():
    assert answer_text("a <answer> 1 </answer> b <answer>2</answer>") == "2"
    assert answer_text("no tag") is None


def test_guards_default_reward():
    assert _paid(f"{WORK} <answer>4</answer>") == (pytest.approx(1.1), True)
    assert _paid(f"{WORK} <answer>4</answer>", score=0.0) == (pytest.approx(0.1), True)
    assert _paid("short <answer>4</answer>") == (0.0, True)  # too little working: nothing
    assert _paid(f"{WORK} 4") == (0.0, True)  # no tag: no score, no bonus
    two = f"{WORK} <answer>4</answer><answer>4</answer>"
    assert _paid(two) == (1.0, True)  # scored, but not well-formed: no bonus
    assert _paid(f"{WORK} <answer>4</answer>", n_tokens=512, finish="length") == (1.0, False)


def test_unknown_guard():
    with pytest.raises(ValueError, match="unknown reward guards"):
        make_guards(RewardsConfig(guards=["nope"]), 512)


class SlowSource:
    def score(self, problem, answer):
        if answer == "slow":
            time.sleep(30)
        if answer == "boom":
            raise RuntimeError("checker bug")
        return float(answer == "ok")


def test_pool_timeout_and_errors():
    pool = RewardPool(SlowSource(), timeout_s=2, workers=2)
    try:
        items = [(P, f"<answer>{a}</answer>") for a in ("ok", "slow", "boom", "no")] + [(P, "ok")]
        t0 = time.monotonic()
        assert pool.score(items) == [1.0, 0.0, 0.0, 0.0, 0.0]
        assert time.monotonic() - t0 < 20
        assert (pool.timeouts, pool.errors) == (1, 1)
        assert pool.score([(P, "<answer>ok</answer>")]) == [1.0]  # the pool was replaced
    finally:
        pool.close()


@pytest.mark.parametrize("workers, answers", [
    (1, ["slow", "ok"]),
    (2, ["slow", "slow", "slow", "ok", "ok"]),
])
def test_pool_hung_checks_do_not_zero_queued_answers(workers, answers):
    pool = RewardPool(SlowSource(), timeout_s=2, workers=workers)
    try:
        scores = pool.score([(P, f"<answer>{a}</answer>") for a in answers])
        assert scores == [float(a == "ok") for a in answers]
        assert (pool.timeouts, pool.errors) == (answers.count("slow"), 0)
    finally:
        pool.close()


class BrokenWarmSource(SlowSource):
    def warm(self):
        raise RuntimeError("warm bug")


@pytest.mark.parametrize("source, answer, message", [
    (SlowSource(), "boom", "checker bug"),
    (BrokenWarmSource(), "no", "warm bug"),
])
def test_pool_warns_once_with_traceback(source, answer, message):
    items = [(P, f"<answer>{answer}</answer>")] * 2
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pool = RewardPool(source, timeout_s=10, workers=2)
        try:
            assert pool.score(items) == [0.0, 0.0]
            assert pool.score(items) == [0.0, 0.0]
            assert pool.errors == (4 if answer == "boom" else 0)
        finally:
            pool.close()
    ours = [str(w.message) for w in caught if w.category is RuntimeWarning]
    assert len(ours) == 1
    assert message in ours[0] and "Traceback" in ours[0]


def test_score_group():
    pool = RewardPool(SlowSource(), timeout_s=10, workers=1)
    text = f"{WORK} <answer>ok</answer>"
    done, long, cut, paid = (_r(text), _r(text, finish="length"), _r(text, finish="cancelled"),
                             _r(text))
    unstarted = _r("", finish="cancelled")
    unstarted.token_ids = []
    paid.reward = 0.3  # scored by a cluster worker
    try:
        score_group(pool, make_guards(RewardsConfig(guards=["answer_tag"]), 512),
                    [done, long, cut, paid, unstarted])
    finally:
        pool.close()
    assert [r.reward for r in (done, long, cut, paid, unstarted)] == [1.0, 1.0, 0.0, 0.3, 0.0]
    assert [r.in_loss for r in (done, long, cut, paid, unstarted)] == [
        True, False, True, True, False]
