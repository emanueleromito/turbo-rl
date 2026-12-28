"""tasks.source verifiers against the real verifiers package. Skipped when it is not installed
(it is not a turbo-rl dependency); docs/guides/verifiers.md says how to run it."""

import sys
import textwrap

import pytest

vf = pytest.importorskip("verifiers")
datasets = pytest.importorskip("datasets")

from turbo_rl.config import VerifiersConfig  # noqa: E402
from turbo_rl.tasks import verifiers_env  # noqa: E402
from turbo_rl.tasks.base import EVAL_SEED_START  # noqa: E402

ENV = textwrap.dedent('''
    import datasets
    import verifiers as vf


    def rows(start, n):
        return datasets.Dataset.from_list([
            {"prompt": [{"role": "user", "content": f"What is {i} + {i + 1}?"}],
             "answer": str(2 * i + 1)} for i in range(start, start + n)])


    async def correct(completion, answer, parser, **kwargs) -> float:
        return float((parser.parse_answer(completion) or "").strip() == answer)


    def load_environment(num_eval=4, overlap=0, judge=False, multi=False):
        rubric = vf.Rubric(funcs=[correct])
        if judge:
            rubric = vf.RubricGroup(rubrics=[rubric, vf.JudgeRubric(judge_client=object())])
        kw = dict(dataset=lambda: rows(0, 12),
                  eval_dataset=lambda: datasets.concatenate_datasets(
                      [rows(0, overlap), rows(100, num_eval - overlap)]),
                  system_prompt="Answer with the number only.", rubric=rubric)
        if multi:
            class Chat(vf.MultiTurnEnv):
                async def env_response(self, messages, state, **k):
                    return [{"role": "user", "content": "again"}]
            return Chat(max_turns=2, **kw)
        return vf.SingleTurnEnv(**kw)
''')


@pytest.fixture
def env_module(tmp_path, monkeypatch):
    (tmp_path / "tr_real_env.py").write_text(ENV, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    verifiers_env._ENVS.clear()
    verifiers_env._PREPARED.clear()
    yield
    sys.modules.pop("tr_real_env", None)
    verifiers_env._ENVS.clear()
    verifiers_env._PREPARED.clear()


def make(**args):
    opts = {k: args.pop(k) for k in ("allow_judge",) if k in args}
    return verifiers_env.VerifiersSource(VerifiersConfig(env="tr-real-env", args=args, **opts))


def test_real_single_turn(env_module):
    src = make(overlap=2)
    assert (len(src), src.eval_size) == (10, 4)
    p = src.build("tr-real-env", 0, "en", 0)
    assert (p.system, p.prompt) == ("Answer with the number only.", "What is 2 + 3?")
    assert src.score(p, "5") == 1.0 and src.score(p, "6") == 0.0
    e = src.build("tr-real-env", EVAL_SEED_START + 3, "en", 0)
    assert e.prompt == "What is 101 + 102?" and src.score(e, "203") == 1.0


def test_real_refusals(env_module):
    with pytest.raises(NotImplementedError, match="multi-turn"):
        make(multi=True)
    with pytest.raises(ValueError, match="allow_judge"):
        make(judge=True)
