"""transformers engine for tests and CPU runs.

Groups are decoded one at a time (a lock), the G samples of a group as one batch sharing the
prompt. Each sample draws from its own generator seeded with `sample_seed(seed, index)`, as the
vLLM engine seeds its requests. Sampling is plain temperature sampling (no top-p, no top-k);
`greedy=True` takes the arg-max instead (evaluation).

With LoRA each weight version is a peft adapter "v`<version>`" on one base model, chosen before each
forward. A group keeps the version that was the newest when it was submitted.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field

import torch

from turbo_rl.engine.base import Rollout
from turbo_rl.engine.prompting import encode_prompt
from turbo_rl.engine.vllm import max_slots_for, sample_seed
from turbo_rl.tasks.base import Problem

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


def _eos_ids(tokenizer, model) -> set[int]:
    ids = {tokenizer.eos_token_id}
    gen = getattr(model, "generation_config", None)
    extra = getattr(gen, "eos_token_id", None) if gen is not None else None
    ids |= set(extra) if isinstance(extra, list) else {extra}
    return {i for i in ids if i is not None}


@dataclass
class _Group:
    version: int
    limit: int
    toks: list[list[int]]
    stopped: set[int] = field(default_factory=set)  # samples that ended with an EOS token
    cancelled: bool = False

    def done(self, i: int) -> bool:
        return i in self.stopped or len(self.toks[i]) >= self.limit


class HFEngine:
    """The `hf` backend: plain transformers generation. Slow, for tests and CPU runs."""

    def __init__(self, cfg, tokenizer, model=None) -> None:
        if model is None:
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(
                cfg.model.name, revision=cfg.model.revision, dtype=DTYPES[cfg.model.dtype])
        self.cfg, self.tokenizer = cfg, tokenizer
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_slots = max_slots_for(cfg.rollout)
        self.eos = _eos_ids(tokenizer, self.model)
        self.lora = cfg.model.lora.enabled
        if self.lora:  # version 0: a new adapter changes nothing
            from turbo_rl.trainer.ddp import add_lora

            self.model = add_lora(self.model, cfg, "v0").eval()
        self._version = 0
        self._busy = 0
        self._groups: dict[int, _Group] = {}  # queued or running
        self._lock = threading.Lock()  # held for a whole group
        self._forward_lock = threading.Lock()  # one of: forward pass, adapter change

    async def generate(self, problem: Problem, n: int, group_id: int, seed: int,
                       greedy: bool = False, max_new_tokens: int | None = None) -> list[Rollout]:
        if group_id in self._groups:
            raise ValueError(f"group {group_id} is already generating")
        limit = max_new_tokens or self.cfg.rollout.max_new_tokens
        group = self._groups[group_id] = _Group(self._version, limit, [[] for _ in range(n)])
        try:
            return await asyncio.to_thread(self._generate, group, problem, n, group_id, seed,
                                           greedy)
        finally:
            group.cancelled = True  # stops the thread if this task was cancelled
            del self._groups[group_id]

    def cancel(self, group_id: int) -> None:
        if group := self._groups.get(group_id):
            group.cancelled = True

    def busy_slots(self) -> int:
        return self._busy

    def progress(self, group_id: int) -> list[tuple[int, bool]] | None:
        group = self._groups.get(group_id)
        if group is None:
            return None
        return [(len(t), group.done(i)) for i, t in enumerate(group.toks)]

    def load_weights(self, version: int, weights) -> None:
        if self.lora:
            self._load_adapter(version, dict(weights))
            return
        params = dict(self.model.named_parameters())
        with self._lock, torch.no_grad():
            for name, tensor in weights:
                params[name.replace("_checkpoint_wrapped_module.", "")].copy_(tensor)
            self._version = version

    def _load_adapter(self, version: int, tensors: dict) -> None:
        from peft import set_peft_model_state_dict

        name = f"v{version}"
        with self._forward_lock:
            if name not in self.model.peft_config:
                self.model.add_adapter(name, self.model.peft_config[f"v{self._version}"])
            set_peft_model_state_dict(self.model, tensors, adapter_name=name)
            self._version = version

    def unload_version(self, version: int) -> None:
        if self.lora and f"v{version}" in self.model.peft_config:
            with self._forward_lock:
                self.model.delete_adapter(f"v{version}")

    def _forward(self, version: int, **kw):
        with self._forward_lock:
            if self.lora:
                self.model.set_adapter(f"v{version}", inference_mode=True)
            return self.model(use_cache=True, **kw)

    @torch.no_grad()
    def _generate(self, group, problem, n, gid, seed, greedy) -> list[Rollout]:
        toks = group.toks
        lps: list[list[float]] = [[] for _ in range(n)]
        with self._lock:
            if not self.lora:
                group.version = self._version  # one set of weights: the one there at the start
            version = group.version
            live = [] if group.cancelled else list(range(n))
            if live:
                prompt = encode_prompt(self.tokenizer, problem, self.cfg.model.thinking)
                gens = [torch.Generator(self.device).manual_seed(sample_seed(seed, i))
                        for i in range(n)]
                temp = self.cfg.rollout.temperature
                out = self._forward(version,
                                    input_ids=torch.tensor([prompt] * n, device=self.device))
            while live and not group.cancelled:
                self._busy = len(live)
                logp = (out.logits[:, -1].float() / temp).log_softmax(-1)
                for i in live:
                    if greedy:
                        tok = int(logp[i].argmax())
                    else:
                        tok = int(torch.multinomial(logp[i].exp(), 1, generator=gens[i]))
                    lps[i].append(float(logp[i, tok]))
                    toks[i].append(tok)
                    if tok in self.eos:
                        group.stopped.add(i)
                live = [i for i in live if not group.done(i)]
                if live:  # finished rows are fed their last token and ignored
                    nxt = torch.tensor([[t[-1]] for t in toks], device=self.device)
                    out = self._forward(version, input_ids=nxt, cache=out.cache)
            self._busy = 0
        res = []
        for i in range(n):
            reason = ("stop" if i in group.stopped
                      else "length" if group.done(i) else "cancelled")
            text = self.tokenizer.decode(toks[i], skip_special_tokens=True)
            res.append(Rollout(problem, gid, toks[i], lps[i], text, version, reason,
                               in_loss=bool(toks[i])))
        return res
