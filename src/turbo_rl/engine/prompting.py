from __future__ import annotations

from turbo_rl.tasks.base import Problem


def encode_prompt(tokenizer, problem: Problem, thinking: bool = False) -> list[int]:
    """Prompt token ids, tokenized as TRL 1.20 did in the pilot (chat template)."""
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": problem.prompt}]
        if problem.system:
            messages.insert(0, {"role": "system", "content": problem.system})
        out = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            enable_thinking=thinking,
        )
        return list(out["input_ids"])
    text = f"{problem.system}\n\n{problem.prompt}" if problem.system else problem.prompt
    return list(tokenizer(text)["input_ids"])
