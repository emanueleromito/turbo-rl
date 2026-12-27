"""CPU tests of the QLoRA wiring: config checks, the bitsandbytes settings, the model loader and
the engine arguments. bitsandbytes is not imported: the 4-bit load itself is faked. The real
check (engine and trainer agree on a 4-bit base) is in tests/test_gpu.py."""

import pytest
import torch

from conftest import make_model
from turbo_rl.config import Config
from turbo_rl.engine.vllm import quantization_kwargs
from turbo_rl.trainer import ddp
from turbo_rl.trainer.ddp import Trainer, load_model, quantization_config

LORA = {"enabled": True, "rank": 4, "alpha": 8}


def _cfg(model=None, backend="vllm"):
    return Config.model_validate({"model": model or {}, "rollout": {"backend": backend}})


def test_quantize_needs_lora_and_the_vllm_engine():
    with pytest.raises(ValueError, match="lora"):
        _cfg({"quantize": "nf4"})
    with pytest.raises(ValueError, match="hf engine"):
        _cfg({"quantize": "nf4", "lora": LORA}, backend="hf")
    cfg = _cfg({"quantize": "nf4", "lora": LORA})
    assert cfg.model.quantize == "nf4" and cfg.model.engine_quantized
    assert _cfg().model.quantize == "none"


def test_quantization_config():
    assert quantization_config(_cfg()) is None
    for dtype, torch_dtype in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
        q = quantization_config(_cfg({"quantize": "nf4", "lora": LORA, "dtype": dtype}))
        assert q.load_in_4bit and q.bnb_4bit_quant_type == "nf4"
        assert q.bnb_4bit_use_double_quant and q.bnb_4bit_compute_dtype == torch_dtype


def test_engine_serves_the_same_base_unless_told_not_to():
    assert quantization_kwargs(_cfg()) == {}
    assert quantization_kwargs(_cfg({"quantize": "nf4", "lora": LORA})) == {
        "quantization": "bitsandbytes"}
    assert quantization_kwargs(_cfg({"quantize": "nf4", "lora": LORA,
                                     "engine_quantized": False})) == {}


class _Fake:
    calls: list = []

    @classmethod
    def from_pretrained(cls, name, **kw):
        cls.calls.append((name, kw))
        return cls()

    def to(self, *a, **kw):
        self.moved = a
        return self


def test_load_model(monkeypatch):
    import transformers

    _Fake.calls = []
    monkeypatch.setattr(transformers, "AutoModelForCausalLM", _Fake)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    plain = load_model(_cfg({"revision": "abc"}), "cpu")
    assert plain.moved == ("cpu",)
    name, kw = _Fake.calls[-1]
    assert kw == {"revision": "abc", "dtype": torch.float32}

    cfg = _cfg({"quantize": "nf4", "lora": LORA})
    with pytest.raises(RuntimeError, match="CUDA"):
        load_model(cfg, "cpu")
    q = load_model(cfg, "cuda")
    assert not hasattr(q, "moved")  # bitsandbytes places the weights itself
    name, kw = _Fake.calls[-1]
    assert name == cfg.model.name and kw["device_map"] == {"": 3}
    assert kw["dtype"] == torch.float32 and kw["quantization_config"].load_in_4bit


def test_trainer_leaves_a_4bit_model_in_place(tokenizer, monkeypatch):
    """A model bitsandbytes loaded is not moved or cast; LoRA is still added on top."""
    model = make_model(tokenizer)
    model.is_loaded_in_4bit = True

    def refuse(*a, **kw):
        raise AssertionError(".to() on a 4-bit model")

    monkeypatch.setattr(model, "to", refuse)
    cfg = Config.model_validate({"model": {"lora": LORA}, "rollout": {"backend": "hf"}})
    trainer = Trainer(cfg, tokenizer, model)
    assert trainer.peft is not None
    assert all("lora_" in n for n, p in trainer.model.named_parameters() if p.requires_grad)


def test_trainer_loads_through_load_model(tokenizer, monkeypatch):
    seen = []

    def fake(cfg, device):
        seen.append(device)
        return make_model(tokenizer)

    monkeypatch.setattr(ddp, "load_model", fake)
    Trainer(Config.model_validate({"rollout": {"backend": "hf"}}), tokenizer)
    assert seen == ["cuda" if torch.cuda.is_available() else "cpu"]
