"""Trainer rank: gradients accumulated over micro-batches and calls, summed over the ranks when
torch.distributed is running, one optimizer step per batch. With LoRA only the adapter is trained,
exchanged and handed to the engine.

Weights are kept in float32 and the forward runs under autocast in the run dtype, as TRL 1.20.0
does with `bf16=True`. Optimizer, clipping and schedule are TRL's defaults: AdamW (0.9, 0.999,
1e-8, no weight decay), gradient norm clipped at `max_grad_norm`, constant lr after a linear
warm-up.
"""

from __future__ import annotations

import math

import torch
from torch.utils.checkpoint import checkpoint

from turbo_rl.engine.prompting import encode_prompt
from turbo_rl.trainer.loss import decoupled_loss, grpo_loss

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}
# Under fp16 small gradients round to 0 and large ones overflow. The loss is a sum over tokens, so
# it is already thousands of times TRL's mean loss and needs little extra scaling.
FP16_LOSS_SCALE = 16.0


def _row_logps(hidden, ids, head, temperature):
    logits = head(hidden).float() / temperature
    return logits.gather(-1, ids.unsqueeze(-1)).squeeze(-1) - logits.logsumexp(-1)


def completion_logps(model, prompt_ids, prompt_mask, completion_ids, completion_mask,
                     temperature: float = 1.0):
    """Per-token log-probabilities (B, C) of the completion tokens, in float32, with the logits
    divided by the sampling temperature (as TRL `_get_per_token_logps_and_entropies`, and as the
    engines report their log-probabilities).

    Prompts are left-padded and completions right-padded, as in TRL. The LM head and the
    log-softmax run one row at a time under activation checkpointing, so the (B, C, vocab)
    logits are never held for the backward pass.
    """
    ids = torch.cat([prompt_ids, completion_ids], 1)
    mask = torch.cat([prompt_mask, completion_mask], 1)
    hidden = model.base_model(input_ids=ids, attention_mask=mask).last_hidden_state
    p, c = prompt_ids.size(1), completion_ids.size(1)
    hidden = hidden[:, p - 1 : p + c - 1]
    head = model.get_output_embeddings()
    rows = [checkpoint(_row_logps, hidden[i], completion_ids[i], head, temperature,
                       use_reentrant=False)
            for i in range(ids.size(0))]
    return torch.stack(rows)


def _gaps(trainer_logps, rollouts) -> list[float]:
    """|trainer - engine| log-probability per sampled token."""
    return [abs(a - b) for lp, r in zip(trainer_logps, rollouts) for a, b in zip(lp, r.logprobs)]


def collate(tokenizer, rollouts, device, thinking=False):
    """Tensors for `completion_logps`: left-padded prompts, right-padded completions."""
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    prompts = [encode_prompt(tokenizer, r.problem, thinking) for r in rollouts]
    comps = [r.token_ids for r in rollouts]
    p, c = max(map(len, prompts)), max(map(len, comps))

    def t(rows):
        return torch.tensor(rows, dtype=torch.long, device=device)

    return (t([[pad] * (p - len(x)) + x for x in prompts]),
            t([[0] * (p - len(x)) + [1] * len(x) for x in prompts]),
            t([x + [pad] * (c - len(x)) for x in comps]),
            t([[1] * len(x) + [0] * (c - len(x)) for x in comps]))


def _distributed() -> bool:
    # vLLM's in-process executor also starts a process group, of size 1
    return torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1


def add_lora(model, cfg, adapter_name: str = "default"):
    """`model` wrapped by peft with a new adapter on every linear layer but the LM head. The
    initial values depend on the run seed only, so every trainer rank starts from the same ones."""
    from peft import LoraConfig, get_peft_model

    lora = LoraConfig(r=cfg.model.lora.rank, lora_alpha=cfg.model.lora.alpha,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    with torch.random.fork_rng():
        torch.manual_seed(cfg.run.seed)
        return get_peft_model(model, lora, adapter_name=adapter_name)


def quantization_config(cfg):
    """bitsandbytes settings of the 4-bit base, or None. NF4 with double quantization, computed
    in the run dtype: what vLLM's in-flight bitsandbytes loader is believed to use (not checked
    against its source; `tests/test_gpu.py` measures the gap)."""
    if cfg.model.quantize == "none":
        return None
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=cfg.model.quantize,
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=DTYPES[cfg.model.dtype])


def load_model(cfg, device: str):
    """The trainer's model: float32 weights on `device`; with `model.quantize` the linear
    layers in 4-bit (bitsandbytes places them itself, on the current CUDA device) and the rest
    (embeddings, norms, LM head) in float32."""
    from transformers import AutoModelForCausalLM

    quant = quantization_config(cfg)
    kwargs = dict(revision=cfg.model.revision, dtype=torch.float32)
    if quant is None:
        return AutoModelForCausalLM.from_pretrained(cfg.model.name, **kwargs).to(device)
    if device != "cuda":
        raise RuntimeError("model.quantize needs a CUDA GPU (bitsandbytes)")
    return AutoModelForCausalLM.from_pretrained(
        cfg.model.name, quantization_config=quant,
        device_map={"": torch.cuda.current_device()}, **kwargs)


class Trainer:
    def __init__(self, cfg, tokenizer, model=None) -> None:
        from transformers import get_constant_schedule_with_warmup

        self.cfg, self.tokenizer = cfg, tokenizer
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if model is None:
            model = load_model(cfg, self.device)
        if not getattr(model, "is_loaded_in_4bit", False):  # bitsandbytes refuses .to()
            model = model.to(self.device, torch.float32)
        self.lm = model  # under LoRA it holds the adapter layers
        self.peft = add_lora(self.lm, cfg) if cfg.model.lora.enabled else None
        self.model = self.peft or self.lm
        if cfg.model.gradient_checkpointing:
            self.lm.gradient_checkpointing_enable({"use_reentrant": False})
        self.lm.config.use_cache = False
        self.model.train()
        t = cfg.train
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=t.learning_rate,
                                     betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        self.sched = get_constant_schedule_with_warmup(self.opt, t.warmup_steps)
        self.version = 0
        self.loss_scale = FP16_LOSS_SCALE if cfg.model.dtype == "fp16" else 1.0
        self._reset()

    def _autocast(self):
        return torch.autocast(torch.device(self.device).type, dtype=DTYPES[self.cfg.model.dtype])

    def _micro_batches(self, rows):
        size = self.cfg.train.micro_batch or max(len(rows), 1)
        return [rows[i : i + size] for i in range(0, len(rows), size)]

    def logps(self, rollouts) -> list[list[float]]:
        """Trainer log-probabilities of each rollout's tokens under the current weights."""
        out = []
        with torch.no_grad():
            for mb in self._micro_batches([r for r in rollouts if r.token_ids]):
                p_ids, p_mask, c_ids, c_mask = collate(self.tokenizer, mb, self.device,
                                                       self.cfg.model.thinking)
                with self._autocast():
                    lp = completion_logps(self.lm, p_ids, p_mask, c_ids, c_mask,
                                          self.cfg.rollout.temperature)
                out += [lp[i, : len(r.token_ids)].tolist() for i, r in enumerate(mb)]
        return out

    def _reset(self) -> None:
        """Forget the gradients and statistics of the step being accumulated."""
        self.opt.zero_grad(set_to_none=True)
        self._stats = [0.0] * 5  # in-loss tokens, loss sum, forwarded rollouts, gap sum, gaps
        self._seen: list = []  # rollouts whose agreement gap can be measured

    def _fresh(self, rollout) -> bool:
        """Generated by the current weights. Strict full fine-tuning has no version lag."""
        strict_full = self.peft is None and self.cfg.mode == "strict"
        return strict_full or rollout.version == self.version

    def _loss_sum(self, lp, mask, rollouts, adv):
        """Loss summed over the tokens: plain for fresh rollouts, decoupled for older ones."""
        t = self.cfg.train
        fresh = torch.tensor([self._fresh(r) for r in rollouts], device=self.device)
        loss = grpo_loss(lp[fresh], adv[fresh], mask[fresh], 1, t.clip_epsilon)
        if fresh.all():
            return loss
        width, old = lp.size(1), ~fresh
        behav = torch.tensor([r.logprobs + [0.0] * (width - len(r.logprobs)) for r in rollouts],
                             device=self.device)
        # no optimizer step has happened since: the weights before the update are the current ones
        return loss + decoupled_loss(lp[old], lp[old].detach(), behav[old], adv[old], mask[old],
                                     1, t.clip_epsilon, t.is_weight_cap)

    def accumulate(self, rollouts, advantages: list[float]) -> None:
        """Add the gradients of these rollouts to the current step, as sums over tokens.
        Rollouts out of the loss or with zero advantage add exactly 0 to the loss and its
        gradient, so they are not forwarded unless `train.train_zero_advantage` is set; in-loss
        ones always count in the token total."""
        rows = [(r, a) for r, a in zip(rollouts, advantages) if r.in_loss and r.token_ids]
        self._stats[0] += sum(len(r.token_ids) for r, _ in rows)
        # similar lengths together, as TRL: less padding, and the loss is a sum over tokens anyway
        keep_zero = self.cfg.train.train_zero_advantage
        rows = sorted(((r, a) for r, a in rows if a != 0 or keep_zero),
                      key=lambda x: len(x[0].token_ids))
        self._stats[2] += len(rows)
        self._seen += [r for r in rollouts if r.token_ids and self._fresh(r)]
        for mb in self._micro_batches(rows):
            rs = [r for r, _ in mb]
            p_ids, p_mask, c_ids, c_mask = collate(self.tokenizer, rs, self.device,
                                                   self.cfg.model.thinking)
            adv = torch.tensor([a for _, a in mb], dtype=torch.float32, device=self.device)
            with self._autocast():
                lp = completion_logps(self.lm, p_ids, p_mask, c_ids, c_mask,
                                      self.cfg.rollout.temperature)
            loss = self._loss_sum(lp, c_mask.float(), rs, adv)
            (loss * self.loss_scale).backward()
            self._stats[1] += loss.item()
            fresh = [(lp[i, : len(r.token_ids)].tolist(), r) for i, r in enumerate(rs)
                     if self._fresh(r)]
            self._add_gaps(_gaps([x for x, _ in fresh], [r for _, r in fresh]))

    def _add_gaps(self, gaps: list[float]) -> None:
        self._stats[3] += sum(gaps)
        self._stats[4] += len(gaps)

    def _summed(self, values: list[float]) -> list[float]:
        """Sum over the trainer ranks."""
        if not _distributed():
            return values
        t = torch.tensor(values, dtype=torch.float64, device=self.device)
        torch.distributed.all_reduce(t)
        return t.tolist()

    def finish_step(self) -> dict:
        """One optimizer step on the accumulated gradients of all ranks, divided by the number
        of in-loss tokens. Every rank must call it, also one that had no rollouts.
        Under fp16 a step whose gradients overflowed changes no weight and halves the loss scale."""
        n_tokens, loss, forwarded, gap_sum, n_gaps = self._summed(self._stats)
        if not n_gaps:  # no fresh rollout forwarded: measure on those with zero advantage
            self._add_gaps(_gaps(self.logps(self._seen), self._seen))
            gap_sum, n_gaps = self._summed(self._stats[3:])
        if not math.isfinite(loss):  # the forward overflowed: a smaller loss scale cannot help
            raise FloatingPointError(f"the loss is {loss} at version {self.version}")
        if forwarded:
            for p in self.params:
                if _distributed():
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    torch.distributed.all_reduce(p.grad)
                if p.grad is not None:
                    p.grad /= max(n_tokens, 1) * self.loss_scale
        lr = self.sched.get_last_lr()[0]
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(self.params, self.cfg.train.max_grad_norm))
        # the gradients are already summed over the ranks, so every rank takes the same branch
        skipped = self.cfg.model.dtype == "fp16" and not math.isfinite(grad_norm)
        if skipped:
            self.loss_scale /= 2
        else:
            self.opt.step()
            self.sched.step()
        self.version += 1
        self._reset()
        return {"loss": loss / max(n_tokens, 1), "grad_norm": None if skipped else grad_norm,
                "lr": lr, "skipped_step": skipped,
                "trained_tokens": int(n_tokens), "forwarded_rollouts": int(forwarded),
                "agreement_gap": gap_sum / n_gaps if n_gaps else None}

    def step(self, rollouts, advantages: list[float]) -> dict:
        self.accumulate(rollouts, advantages)
        return self.finish_step()

    def weights(self):
        """(name, tensor) pairs for the engine; under LoRA the adapter only, in peft's names."""
        if self.peft is None:
            return ((n, p.detach()) for n, p in self.model.named_parameters())
        from peft import get_peft_model_state_dict

        # False: the default may query the hub to see whether the embeddings were resized
        return iter(get_peft_model_state_dict(self.model, save_embedding_layers=False).items())

    def state_dict(self) -> dict:
        """State between two steps. The tensors are the live ones, not copies."""
        return {"weights": {n: p.detach() for n, p in self.model.named_parameters()
                            if p.requires_grad},
                "optimizer": self.opt.state_dict(), "scheduler": self.sched.state_dict(),
                "version": self.version, "loss_scale": self.loss_scale}

    def load_state_dict(self, state: dict) -> None:
        with torch.no_grad():
            for n, p in self.model.named_parameters():
                if p.requires_grad:
                    p.copy_(state["weights"][n])
        self.opt.load_state_dict(state["optimizer"])
        self.sched.load_state_dict(state["scheduler"])
        self.version = state["version"]
        self.loss_scale = state.get("loss_scale", self.loss_scale)
        self._reset()

    def set_learning_rate(self, lr: float) -> None:
        """Change the base learning rate between steps; the warm-up factor still applies."""
        for group, base in zip(self.opt.param_groups, self.sched.base_lrs):
            group["lr"] = group["lr"] * lr / base
            group["initial_lr"] = lr
        self.sched.base_lrs = [lr] * len(self.sched.base_lrs)
        self.sched._last_lr = [g["lr"] for g in self.opt.param_groups]
