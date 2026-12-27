from verifiers.rubrics.rubric import Rubric


class JudgeRubric(Rubric):
    def __init__(self, parser=None, parallelize_scoring=False, judge_client=None,
                 judge_model="gpt-4.1-nano", judge_sampling_args=None, judge_prompt=""):
        super().__init__(parser=parser)
        self.judge_client, self.judge_model = judge_client, judge_model
