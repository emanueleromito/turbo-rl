from verifiers.rubrics.rubric import Rubric


class RubricGroup(Rubric):
    def __init__(self, rubrics, **kwargs):
        self.rubrics = rubrics
        super().__init__(**kwargs)

    @property
    def has_group_rewards(self) -> bool:
        return any(r.has_group_rewards for r in self.rubrics)

    @property
    def has_advantages(self) -> bool:
        return any(r.has_advantages for r in self.rubrics)

    async def score_rollout(self, state):
        total, metrics = 0.0, {}
        original_reward = state.get("reward", 0.0)
        for rubric in self.rubrics:
            await rubric.score_rollout(state)
            total += state.get("reward", 0.0)
            metrics.update(state.get("metrics") or {})
            state["reward"] = original_reward
        state["reward"], state["metrics"] = total, metrics
