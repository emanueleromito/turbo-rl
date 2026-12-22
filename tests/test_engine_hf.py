import asyncio
import copy
import threading

import torch

from conftest import make_model
from turbo_rl.buffer import TrajectoryBuffer, lagged_token_share
from turbo_rl.config import Config
from turbo_rl.engine.hf import HFEngine
from turbo_rl.engine.prompting import encode_prompt
from turbo_rl.tasks.base import Problem
from turbo_rl.trainer.ddp import Trainer, _gaps

P = Problem("t", 0, "en", 0, "1+1=?", "Answer in tags.")


def _cfg(**rollout):
    cfg = Config()
    cfg.rollout = cfg.rollout.model_copy(update={"backend": "hf", "max_new_tokens": 8,
                                                 "over_request": 1.0, **rollout})
    return cfg


def test_prompt_uses_chat_template(tokenizer):
    text = tokenizer.decode(encode_prompt(tokenizer, P))
    assert text == ("<|im_start|>system\nAnswer in tags.<|im_end|>\n"
                    "<|im_start|>user\n1+1=?<|im_end|>\n<|im_start|>assistant\n")


def test_thinking_reaches_the_template(tokenizer):
    tokenizer = copy.deepcopy(tokenizer)
    tokenizer.chat_template += "{% if not enable_thinking %}<think></think>{% endif %}"
    off, on = (tokenizer.decode(encode_prompt(tokenizer, P, t)) for t in (False, True))
    assert off != on and off.startswith(on)


def test_generate_deterministic_and_greedy(tokenizer):
    eng = HFEngine(_cfg(), tokenizer, make_model(tokenizer))
    a = asyncio.run(eng.generate(P, 3, 0, 123))
    b = asyncio.run(eng.generate(P, 3, 1, 123))
    assert [r.token_ids for r in a] == [r.token_ids for r in b]
    assert len({tuple(r.token_ids) for r in a}) > 1  # samples of a group differ
    for r in a:
        assert len(r.token_ids) == len(r.logprobs) and r.finish_reason in ("stop", "length")
        assert all(lp <= 0 for lp in r.logprobs)
    g = asyncio.run(eng.generate(P, 2, 2, 0, greedy=True, max_new_tokens=4))
    assert g[0].token_ids == g[1].token_ids and len(g[0].token_ids) <= 4
    assert eng.busy_slots() == 0


class StepGate:
    """Lets the engine's forward passes through one `release` at a time."""

    def __init__(self, eng):
        self.sem, self.forward, eng._forward = threading.Semaphore(0), eng._forward, self

    def __call__(self, *a, **kw):
        assert self.sem.acquire(timeout=30)
        return self.forward(*a, **kw)


async def until(cond):
    for _ in range(3000):
        if cond():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("timed out")


def test_cancel_idle_group_does_not_poison_a_later_one(tokenizer):
    eng = HFEngine(_cfg(), tokenizer, make_model(tokenizer))
    eng.cancel(7)
    for _ in range(2):  # the second time, 7 has already run and been cancelled again
        out = asyncio.run(eng.generate(P, 2, 7, 0))
        assert all(r.finish_reason in ("stop", "length") and r.token_ids for r in out)
        eng.cancel(7)


def test_cancel_running_and_queued_groups_and_progress(tokenizer):
    eng = HFEngine(_cfg(max_new_tokens=50), tokenizer, make_model(tokenizer))
    eng.eos = set()  # every answer runs to the limit
    gate = StepGate(eng)

    async def go():
        assert eng.progress(1) is None
        running = asyncio.ensure_future(eng.generate(P, 2, 1, 0))
        await asyncio.sleep(0)
        gate.sem.release(3)
        await until(lambda: eng.progress(1) == [(3, False)] * 2)
        queued = asyncio.ensure_future(eng.generate(P, 2, 2, 0))
        await asyncio.sleep(0)
        assert eng.progress(2) == [(0, False)] * 2 and eng.busy_slots() == 2
        eng.cancel(2)
        eng.cancel(1)
        gate.sem.release(200)
        return await running, await queued

    running, queued = asyncio.run(go())
    assert [(r.finish_reason, r.token_ids, r.logprobs, r.text, r.in_loss) for r in queued] == [
        ("cancelled", [], [], "", False)] * 2
    eng._forward = gate.forward
    whole = asyncio.run(eng.generate(P, 2, 3, 0))
    for r, w in zip(running, whole):  # what it had produced: the start of the full answer
        n = len(r.token_ids)
        assert r.finish_reason == "cancelled" and r.in_loss and r.version == 0
        assert 3 <= n < 50 and len(r.logprobs) == n
        assert (r.token_ids, r.logprobs) == (w.token_ids[:n], w.logprobs[:n])
        assert r.text == tokenizer.decode(r.token_ids, skip_special_tokens=True)
    assert eng.progress(1) is None and eng.busy_slots() == 0


def test_weight_sync_and_agreement(tokenizer):
    """After a trainer step the engine holds the trainer's weights; engine and trainer
    log-probabilities of the same tokens agree up to bf16 rounding."""
    cfg = _cfg()
    trainer = Trainer(cfg, tokenizer, make_model(tokenizer, seed=1))
    eng = HFEngine(cfg, tokenizer, make_model(tokenizer, seed=2))
    eng.load_weights(trainer.version, trainer.weights())
    rs = asyncio.run(eng.generate(P, 4, 0, 5))
    gaps = _gaps(trainer.logps(rs), rs)
    assert sum(gaps) / len(gaps) < 0.1
    out = trainer.step(rs, [1.0, -1.0, 0.5, -0.5])
    assert trainer.version == 1 and out["forwarded_rollouts"] == 4
    assert out["trained_tokens"] == sum(len(r.token_ids) for r in rs)
    eng.load_weights(trainer.version, trainer.weights())
    eng_params = dict(eng.model.named_parameters())
    for name, p in trainer.model.named_parameters():
        assert torch.allclose(eng_params[name].float(), p.detach(), atol=1e-2)
    assert lagged_token_share(rs, trainer.version) == 1.0
    buf = TrajectoryBuffer()
    buf.add(rs[:2])
    buf.add(rs[2:])
    assert buf.take(2) == [rs[:2], rs[2:]] and buf.take(2) == []
