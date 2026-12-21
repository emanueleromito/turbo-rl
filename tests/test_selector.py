from collections import Counter
from itertools import islice

import pytest

from turbo_rl.config import Config
from turbo_rl.selector import Selector
from turbo_rl.tasks.base import Problem, TrainSampler


class Source:
    def tasks(self):
        return ["a", "b"]

    def languages(self, task):
        return ["en", "it"]

    def build(self, task, seed, language, difficulty):
        return Problem(task, seed, language, difficulty, f"{task} {seed}")

    def score(self, problem, answer):
        return 0.0


def _problem(task="a", lang="en", difficulty=0):
    return Problem(task, 0, lang, difficulty, "")


def _sampler(selector=None, items=5):
    return TrainSampler(Source(), ["a", "b"], ["all"], items, 3, [], selector=selector)


def test_weight_is_one_minus_average_zero_variance_share():
    s = Selector(Config())
    assert s.weights() == {} and s.weight(("a", 0, "en")) == 1
    s.update(_problem(), [0.0, 0.0, 0.0])
    assert s.weights() == {("a", 0, "en"): pytest.approx(0.9)}
    s.update(_problem(), [1.0, 1.0, 1.0])  # all correct gives no signal either
    assert s.weight(("a", 0, "en")) == pytest.approx(1 - 0.19)
    s.update(_problem(), [0.0, 1.0, 0.0])
    assert s.weight(("a", 0, "en")) == pytest.approx(1 - 0.171)
    for _ in range(100):
        s.update(_problem(lang="it"), [0.0, 0.0])
        s.update(_problem(difficulty=1), [0.0, 1.0])
    assert s.weight(("a", 0, "it")) == 0.1  # floor
    assert s.weight(("a", 1, "en")) == 1
    t = Selector(Config())
    t.load_state_dict(s.state_dict())
    assert t.weights() == s.weights()


def test_sampler_unchanged_without_signal_and_follows_weights():
    plain = list(islice(_sampler(), 40))
    assert list(islice(_sampler(Selector(Config())), 40)) == plain  # every weight is 1
    s = Selector(Config())
    s.share[("a", 0, "en")] = 1.0
    n = Counter((p.task, p.language) for p in islice(_sampler(s, items=1000), 3000))
    others = (n["a", "it"] + n["b", "en"] + n["b", "it"]) / 3
    assert 0.05 < n["a", "en"] / others < 0.15


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("cut", [0, 7, 10, 23])  # one pass is 10 problems
def test_resume_continues_the_same_stream(adaptive, cut):
    def selector():
        return Selector(Config()) if adaptive else None

    def draw(it, sel, n):
        out = []
        for _ in range(n):
            out.append(next(it))
            if sel:
                sel.update(out[-1], [0.0, float(out[-1].task == "b")])
        return out

    sel = selector()
    one = _sampler(sel)
    next(iter(one))  # e.g. the agreement check
    it = iter(one)
    draw(it, sel, cut)
    state, sel_state = one.state_dict(), sel and sel.state_dict()
    rest = draw(it, sel, 30)
    sel2 = selector()
    two = _sampler(sel2)
    two.load_state_dict(state)
    if sel2:
        sel2.load_state_dict(sel_state)
    assert draw(iter(two), sel2, 30) == rest
