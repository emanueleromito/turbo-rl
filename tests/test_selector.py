from collections import Counter
from itertools import islice

import pytest

from turbo_rl.config import Config
from turbo_rl.selector import Curriculum, Selector, make_selector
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


# -- curriculum ------------------------------------------------------------------------------

def _curriculum(**c):
    keys = {"window": 4, "min_groups": 2, "easy": 0.9, "hard": 0.0, "readmit_after": 3, **c}
    return Curriculum(Config.model_validate({"tasks": {"selector": "curriculum",
                                                       "curriculum": keys}}))


class Levels(Source):
    """Levels 0 to 3 exist."""

    def build(self, task, seed, language, difficulty):
        if difficulty > 3:
            raise ValueError("no such level")
        return super().build(task, seed, language, difficulty)


def _bound(cur, difficulty=0, source=None):
    return TrainSampler(source or Levels(), ["a", "b"], ["all"], 5, 3, [], selector=cur,
                        difficulty=difficulty)


def test_curriculum_off_by_default_and_unchanged_without_signal():
    assert Config().tasks.selector == "off"
    assert make_selector(Config()) is None
    assert isinstance(make_selector(Config.model_validate({"tasks": {"selector": "adaptive"}})),
                      Selector)
    plain = list(islice(_sampler(), 40))
    assert list(islice(_bound(_curriculum()), 40)) == plain  # nothing gated yet


def test_curriculum_gates_easy_and_hard_buckets_then_readmits():
    cur = _curriculum(adaptive_weights=False)
    _bound(cur)
    cur.update(_problem("a", "en"), [1.0, 1.0])
    assert cur.weight(("a", 0, "en")) == 1  # one group: under min_groups
    cur.update(_problem("a", "en"), [1.0, 1.0])
    assert cur.weight(("a", 0, "en")) == 0  # solved
    for _ in range(2):
        cur.update(_problem("a", "it"), [0.0, 0.0])
        cur.update(_problem("b", "en"), [1.0, 0.0])
    assert cur.weight(("a", 0, "it")) == 0  # never solved
    assert cur.weight(("b", 0, "en")) == 1  # pass rate 0.5: admitted
    assert sorted({(p.task, p.language) for p in islice(_bound(cur), 40)}) == [
        ("b", "en"), ("b", "it")]
    for _ in range(2):
        cur.step_done()
    assert cur.weight(("a", 0, "en")) == 0
    cur.step_done()
    assert cur.weight(("a", 0, "en")) == 1 and ("a", 0, "en") not in cur.window


def test_curriculum_keeps_one_bucket_open():
    cur = _curriculum(adaptive_weights=False)
    _bound(cur)
    for b in [("a", "en"), ("a", "it"), ("b", "en"), ("b", "it")]:
        for _ in range(2):
            cur.update(_problem(*b), [1.0, 1.0])
    assert sum(cur.weight((t, 0, lang)) for t in "ab" for lang in ("en", "it")) == 1
    assert len(list(islice(_bound(cur), 5))) == 5  # the sampler still finds problems


def test_curriculum_uses_adaptive_weights_for_admitted_buckets():
    cur = _curriculum()
    _bound(cur)
    cur.update(_problem("b", "en"), [0.0, 0.0])  # one group: not gated, but no signal
    assert cur.weight(("b", 0, "en")) == pytest.approx(0.9)
    assert _curriculum(adaptive_weights=False).weight(("b", 0, "en")) == 1


def test_curriculum_promotes_solved_tasks_up_to_the_top_level():
    cur = _curriculum(promote=True, promote_at=0.75, easy=1.0)
    _bound(cur, difficulty={"a": 2})
    assert cur.difficulty("a") == 2 and cur.difficulty("b") == 0
    cur.update(_problem("a", "en", 2), [1.0, 1.0])
    cur.update(_problem("a", "it", 2), [1.0, 0.0])
    assert cur.difficulty("a") == 3  # pooled over languages: 0.75
    assert {p.difficulty for p in islice(_bound(cur, {"a": 2}), 20) if p.task == "a"} == {3}
    for lang in ("en", "it"):
        cur.update(_problem("a", lang, 3), [1.0, 1.0])
    assert cur.difficulty("a") == 3 and cur.top == {"a"}  # level 4 does not build
    for _ in range(4):
        cur.update(_problem("b", "en", 0), [1.0, 1.0])
    assert cur.difficulty("b") == 0  # 0 is the default config, not a level: never promoted
    with pytest.raises(ValueError, match="difficulty >= 1"):
        _bound(_curriculum(promote=True))


@pytest.mark.parametrize("cut", [0, 7, 23])
def test_curriculum_resume_continues_the_same_stream(cut):
    def draw(it, cur, n):
        out = []
        for k in range(n):
            out.append(next(it))
            cur.update(out[-1], [float(out[-1].task == "a"), 1.0])
            if k % 4 == 3:
                cur.step_done()
        return out

    def make():
        cur = _curriculum(promote=True, promote_at=0.7, easy=1.0)
        return cur, _bound(cur, {"a": 1, "b": 1})

    cur, one = make()
    it = iter(one)
    draw(it, cur, cut)
    state, cur_state = one.state_dict(), cur.state_dict()
    rest = draw(it, cur, 30)
    assert cur.difficulty("a") == 3 and cur.difficulty("b") == 1  # a always passes
    cur2, two = make()
    two.load_state_dict(state)
    cur2.load_state_dict(cur_state)
    assert draw(iter(two), cur2, 30) == rest


def test_curriculum_config():
    with pytest.raises(ValueError):
        Config.model_validate({"tasks": {"curriculum": {"easy": 0.2, "hard": 0.5}}})
    with pytest.raises(ValueError):
        Config.model_validate({"tasks": {"curriculum": {"window": 2, "min_groups": 3}}})
    tasks = {"matched": True, "selector": "curriculum"}
    assert Config.model_validate({"tasks": tasks}).tasks.selector == "off"
