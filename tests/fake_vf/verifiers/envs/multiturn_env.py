from verifiers.envs.environment import Environment
from verifiers.rubrics.rubric import Rubric


class MultiTurnMonitorRubric(Rubric):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.add_metric(self.num_turns)

    async def num_turns(self, state) -> int:
        return len(state["trajectory"])


class MultiTurnEnv(Environment):
    def __init__(self, max_turns: int = -1, timeout_seconds: float | None = None, **kwargs):
        super().__init__(**kwargs)
        self.max_turns = max_turns
        self.timeout_seconds = timeout_seconds
        self.add_rubric(MultiTurnMonitorRubric())

    async def env_response(self, messages, state, **kwargs):
        raise NotImplementedError
