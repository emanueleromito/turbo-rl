from verifiers.envs.multiturn_env import MultiTurnEnv


class SingleTurnEnv(MultiTurnEnv):
    def __init__(self, **kwargs):
        super().__init__(max_turns=1, **kwargs)

    async def env_response(self, messages, state, **kwargs):
        raise NotImplementedError("env_response is not implemented for SingleTurnEnv")
