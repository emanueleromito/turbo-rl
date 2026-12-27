import asyncio

import pytest
import torch

from conftest import make_model
from test_engine_hf import StepGate, until
from turbo_rl.config import Config
from turbo_rl.engine.hf import HFEngine
from turbo_rl.tasks.base import Problem
from turbo_rl.trainer import ddp
from turbo_rl.trainer.ddp import Trainer, _gaps

P = Problem("t", 0, "en", 0, "1+1=?")
ADV = [1.0, -1.0, 0.5, -0.5]


def _cfg(**train):
    return Config.model_validate({
        "mode": "carryover",
        "model": {"lora": {"enabled": True, "rank": 4, "alpha": 8}},
        "rollout": {"backend": "hf", "max_new_tokens": 8},
        "train": {"learning_rate": 0.05, **train}})


def _pair(tokenizer, **train):
    cfg = _cfg(**train)
    return (Trainer(cfg, tokenizer, make_model(tokenizer)),
            HFEngine(cfg, tokenizer, make_model(tokenizer)))


def _generate(eng, gid=0):
    return asyncio.run(eng.generate(P, 4, gid, 5))


def _gap(trainer, rollouts):
    gaps = _gaps(trainer.logps(rollouts), rollouts)
    return sum(gaps) / len(gaps)


def test_only_the_adapter_is_trained_and_sent(tokenizer):
    trainer, eng = _pair(tokenizer)
    base = {n: p.clone() for n, p in trainer.model.named_parameters() if "lora_" not in n}
    rs = _generate(eng)
    trainer.step(rs, ADV)
    after = dict(trainer.model.named_parameters())
    assert all(torch.equal(after[n], p) for n, p in base.items())
    names = [n for n, _ in trainer.weights()]
    assert names and all(n.startswith("base_model.model.model.layers.")
                         and n.endswith((".lora_A.weight", ".lora_B.weight")) for n in names)
    assert not any("lm_head" in n for n in names)


def test_engine_and_trainer_agree(tokenizer):
    trainer, eng = _pair(tokenizer)
    before = _generate(eng)
    assert before[0].version == 0 and _gap(trainer, before) < 0.1
    for _ in range(3):
        trainer.step(before, ADV)
    eng.load_weights(trainer.version, trainer.weights())
    after = _generate(eng)
    assert {r.version for r in after} == {3} and _gap(trainer, after) < 0.1
    assert _gap(trainer, before) > 5 * _gap(trainer, after)  # the update is not negligible


def test_running_group_keeps_its_adapter(tokenizer):
    trainer, eng = _pair(tokenizer)
    eng.eos = set()
    reference = _generate(eng)
    trainer.step(reference, ADV)
    gate = StepGate(eng)

    async def go():
        old = asyncio.ensure_future(eng.generate(P, 4, 1, 5))
        await asyncio.sleep(0)
        gate.sem.release(3)
        await until(lambda: eng.progress(1)[0][0] == 3)
        eng.load_weights(1, trainer.weights())
        new = asyncio.ensure_future(eng.generate(P, 4, 2, 5))
        await asyncio.sleep(0)
        gate.sem.release(100)
        return await old, await new

    old, new = asyncio.run(go())
    assert {r.version for r in old} == {0} and {r.version for r in new} == {1}
    assert [(r.token_ids, r.logprobs) for r in old] == [(r.token_ids, r.logprobs)
                                                        for r in reference]
    assert _gap(trainer, new) < 0.1 < _gap(trainer, old)
    eng.unload_version(0)
    eng.unload_version(0)  # already gone
    assert list(eng.model.peft_config) == ["v1"]
    assert _generate(eng)[0].version == 1


def test_older_rollouts_get_the_decoupled_loss(tokenizer, monkeypatch):
    trainer, eng = _pair(tokenizer)
    rs = _generate(eng)
    calls = []
    real = ddp.decoupled_loss

    def spy(lp, prox, behav, adv, mask, n, eps, cap, **kw):
        calls.append((behav, adv, eps, cap))
        torch.testing.assert_close(lp.detach(), prox)
        return real(lp, prox, behav, adv, mask, n, eps, cap, **kw)

    monkeypatch.setattr(ddp, "decoupled_loss", spy)
    trainer.step(rs, ADV)
    assert not calls  # all fresh
    rs[2].version = rs[3].version = trainer.version
    out = trainer.step(rs, ADV)
    (behav, adv, eps, cap), = calls
    assert adv.tolist() == ADV[:2] and (eps, cap) == (0.2, 2.0)
    n = len(rs[0].token_ids)
    assert behav[0, :n].tolist() == pytest.approx(rs[0].logprobs)
    assert out["agreement_gap"] == pytest.approx(_gap_before(rs[2:], tokenizer), abs=0.05)


def _gap_before(rollouts, tokenizer):
    """Gap of the marked-fresh rollouts under the weights after one identical first step."""
    trainer, eng = _pair(tokenizer)
    trainer.step(_generate(eng), ADV)
    return _gap(trainer, rollouts)


def test_decoupled_step_equals_plain_when_prox_is_behav(tokenizer):
    """Old rollouts whose engine log-probabilities equal the trainer's have weight 1."""
    plain, lagged = _pair(tokenizer)[0], _pair(tokenizer)[0]
    rs = _generate(_pair(tokenizer)[1])
    for r, lp in zip(rs, plain.logps(rs)):
        r.logprobs = lp
    a = plain.step(rs, ADV)
    for r in rs:
        r.version = -1
    b = lagged.step(rs, ADV)
    assert b["loss"] == pytest.approx(a["loss"], abs=1e-5) and b["agreement_gap"] is None
    assert b["grad_norm"] == pytest.approx(a["grad_norm"], rel=1e-4)


def test_gradient_checkpointing_reaches_the_adapter(tokenizer):
    grads = []
    for on in (False, True):
        cfg = _cfg()
        cfg.model.gradient_checkpointing = on
        trainer = Trainer(cfg, tokenizer, make_model(tokenizer))
        grads.append(trainer.step(_generate(_pair(tokenizer)[1]), ADV)["grad_norm"])
    assert grads[0] > 0 and grads[1] == pytest.approx(grads[0], rel=1e-3)
