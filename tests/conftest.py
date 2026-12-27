"""Shared CPU fixtures: a byte-level tokenizer with a chat template and a tiny random Qwen3 model,
built offline (nothing is downloaded)."""

import json
import os
from pathlib import Path

import pytest

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def taskgen_dir() -> Path | None:
    """The rlvr-taskgen checkout: $TURBO_RL_TASKGEN_DIR, else the first `rlvr-taskgen` beside
    turbo-rl or beside a parent of it (a git worktree sits under turbo-rl/.claude/worktrees/)."""
    if os.environ.get("TURBO_RL_TASKGEN_DIR"):
        return Path(os.environ["TURBO_RL_TASKGEN_DIR"])
    for parent in Path(__file__).resolve().parents[1:]:
        if (parent / "rlvr-taskgen").is_dir():
            return parent / "rlvr-taskgen"
    return None


def make_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok)
    fast.add_special_tokens({"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>",
                             "additional_special_tokens": ["<|im_start|>"]})
    fast.chat_template = CHAT_TEMPLATE
    return fast


def make_model(tokenizer, seed=0):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=32, max_position_embeddings=1024, tie_word_embeddings=True,
                      eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    return Qwen3ForCausalLM(cfg).eval()


@pytest.fixture(scope="session")
def tokenizer():
    return make_tokenizer()


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory, tokenizer):
    d = tmp_path_factory.mktemp("tiny_model")
    make_model(tokenizer).save_pretrained(d)
    tokenizer.save_pretrained(d)
    return d


def write_jsonl(path, tasks, languages, seeds):
    """Addition problems `a+b` for each (task, seed, language); the answer is the sum."""
    with open(path, "w", encoding="utf-8") as f:
        for t in tasks:
            for s in seeds:
                for lang in languages:
                    a, b = s % 7, s % 5
                    f.write(json.dumps({"task": t, "seed": s, "language": lang,
                                        "prompt": f"[{lang}] {t}: {a}+{b}=?",
                                        "answer": str(a + b),
                                        "system": "Answer in <answer></answer>."}) + "\n")
    return path
