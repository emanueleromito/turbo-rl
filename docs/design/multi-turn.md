# Design: multi-turn envs

Not built. Today `tasks/verifiers_env.py` refuses any env that is not a `SingleTurnEnv`, has tools,
or scores whole groups. Full support needs these pieces, in this order:

1. Turn-by-turn rollouts. A rollout becomes a loop: generate, call the env's `env_response`
    (async) on the messages so far, append its messages, stop on `is_completed`, `max_turns` or
    the token budget. The engine has to keep a request alive across turns, so this lives in
    `engine/` and the controller, not in `tasks/`.
1. Token-id continuity. Each turn continues from the token ids of the previous turns, not from
    a re-rendered chat template, so the trainer sees exactly the tokens the engine sampled.
    Env messages are tokenized once with the chat template and appended as ids.
1. A loss mask over env tokens. Only model tokens get loss; env and tool tokens are context.
    Old log-probs and staleness are per model token.
1. Tools. Pass `tool_defs` to the chat template, parse tool calls from the reply, run them in
    the env (sandboxes may be remote and slow), and add tool time to the rollout budget.
1. Scoring on the full state: `trajectory`, `is_truncated` from the engine (today it is always
    False, so in eval a truncated reply can still score), and `reasoning_content` split from
    the think block instead of passing the raw reply.
1. Group rewards and env-given advantages (`requires_group_rollouts`, `provides_advantages`):
    score a whole group at once in the reward pool, and let the env's advantages replace GRPO's.
1. Few-shot and image prompts, which `Problem` cannot hold today.
