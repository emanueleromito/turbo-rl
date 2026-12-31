"""A fake verifiers env package (env id `vf-fake-env`): "what is a + b?", answer the sum.

Shaped like the fork's dolci_ifeval_env: lazy dataset builders, rows with a `prompt` message
list and a string `answer`, a SingleTurnEnv with a system prompt, an async reward function.
"""

import verifiers as vf

SYSTEM_PROMPT = "Answer with the number only."


def _rows(start: int, n: int, question: bool = False) -> list[dict]:
    out = []
    for i in range(start, start + n):
        text = f"What is {i} + {i + 1}?"
        row = {"answer": str(2 * i + 1), "info": {"i": i}}
        row.update({"question": text} if question else
                   {"prompt": [{"role": "user", "content": text}]})
        out.append(row)
    return out


async def correct(completion, answer, parser, **kwargs) -> float:
    return float((parser.parse_answer(completion) or "").strip() == answer)


def uses_info(info, state) -> float:  # sync, no **kwargs: gets only its own arguments
    assert state["info"] is info
    return 0.0


def cut_off_penalty(completion, answer, parser, state) -> float:  # takes back `correct`
    right = (parser.parse_answer(completion) or "").strip() == answer
    return -float(right) if state["is_truncated"] else 0.0


def load_environment(num_train: int = 20, num_eval: int = 5, eval_overlap: int = 0,
                     kind: str = "single", judge: bool = False, few_shot: bool = False,
                     question: bool = False, zero_cut_off: bool = False, **kwargs):
    def build_dataset():
        return _rows(0, num_train, question)

    def build_eval_dataset():  # eval_overlap: the first rows of training are also eval rows
        return _rows(0, eval_overlap, question) + _rows(1000, num_eval - eval_overlap, question)

    rubric = vf.Rubric(funcs=[correct])
    rubric.add_metric(uses_info)
    if zero_cut_off:  # a cut-off reply scores 0
        rubric.add_reward_func(cut_off_penalty)
    if judge:
        rubric = vf.RubricGroup(rubrics=[rubric, vf.JudgeRubric(judge_client=object())])
    if kind == "group":
        async def best_of(completions, answers) -> list[float]:
            return [0.0] * len(completions)
        rubric.add_reward_func(best_of)
    common = dict(dataset=build_dataset, eval_dataset=build_eval_dataset if num_eval else None,
                  system_prompt=SYSTEM_PROMPT, rubric=rubric,
                  few_shot=[{"role": "user", "content": "1 + 1?"},
                            {"role": "assistant", "content": "2"}] if few_shot else None)
    if kind == "multi":
        class Chat(vf.MultiTurnEnv):
            async def env_response(self, messages, state, **kw):
                return [{"role": "user", "content": "again"}]
        return Chat(max_turns=3, **common)
    if kind == "tools":
        return vf.SingleTurnEnv(tool_defs=[{"name": "add", "description": "", "parameters": {}}],
                                **common)
    return vf.SingleTurnEnv(**common)
