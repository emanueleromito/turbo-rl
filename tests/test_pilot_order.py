"""The training problems are the pilot's: `arm_rows("multi", DEFAULT_TASKS, 240, 42)` in
rlvr-taskgen, same tasks, seeds, languages, system and user prompts, in the same order.
Needs rlvr-taskgen checked out next to turbo-rl and installed; skipped otherwise."""

import itertools
import sys
from pathlib import Path

import pytest

CODE = Path(__file__).resolve().parents[2] / "rlvr-taskgen/experiments/multilingual-rl/code"


@pytest.fixture(scope="module")
def pilot():
    pytest.importorskip("rlvr_taskgen_env")
    if not (CODE / "train_grpo.py").exists():
        pytest.skip("rlvr-taskgen checkout not found next to turbo-rl")
    sys.dont_write_bytecode = True  # never write into the rlvr-taskgen tree
    sys.path.insert(0, str(CODE))
    try:
        import eval_lang_gap
        import train_grpo
    finally:
        sys.path.remove(str(CODE))
    return train_grpo, eval_lang_gap


def test_pilot_order(pilot):
    from turbo_rl.tasks.base import TrainSampler
    from turbo_rl.tasks.rlvr_taskgen import RlvrTaskgenSource

    train_grpo, lg = pilot
    rows = train_grpo.arm_rows("multi", lg.DEFAULT_TASKS, 240, 42)
    assert len(rows) == 2400  # one pass; the pilot trains on the first 200 * 8 = 1600
    ours = TrainSampler(RlvrTaskgenSource(2), lg.DEFAULT_TASKS, ["all"], 240, 42,
                        lg.HELD_OUT_TASKS)
    for row, p in zip(rows, itertools.islice(ours, len(rows))):
        info, msgs = row["info"], row["prompt"]
        assert (p.task, p.language) == (info["task"], info["lang"])
        assert p.seed == info["seed"] + info["idx"]
        assert p.system == msgs[0]["content"] and msgs[0]["role"] == "system"
        assert p.prompt == msgs[-1]["content"] and msgs[-1]["role"] == "user"
