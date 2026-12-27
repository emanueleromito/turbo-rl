import verifiers as vf
from verifiers.parsers.parser import Parser
from verifiers.rubrics.rubric import Rubric


class Environment:
    def __init__(self, dataset=None, eval_dataset=None, system_prompt=None, few_shot=None,
                 parser=None, rubric=None, sampling_args=None, message_type="chat",
                 tool_defs=None, max_workers=512, env_id=None, env_args=None, map_kwargs={},
                 max_seq_len=None, score_rollouts=True, pass_threshold=0.5, **kwargs):
        self.message_type = message_type
        self.tool_defs = tool_defs
        self.system_prompt, self.few_shot = system_prompt, few_shot
        self.parser = parser or Parser()
        self.rubric = rubric or Rubric()
        self.env_id, self.env_args = env_id or "", env_args or {}
        self.dataset = self.eval_dataset = None
        self.dataset_source = None if dataset is None else (
            dataset if callable(dataset) else (lambda ds=dataset: ds))
        self.eval_dataset_source = None if eval_dataset is None else (
            eval_dataset if callable(eval_dataset) else (lambda ds=eval_dataset: ds))
        if dataset is not None and not callable(dataset):
            self.build_dataset()
        if eval_dataset is not None and not callable(eval_dataset):
            self.build_eval_dataset()
        for key, value in kwargs.items():
            setattr(self, key, value)

    @property
    def requires_group_rollouts(self) -> bool:
        return self.rubric.has_group_rewards

    @property
    def provides_advantages(self) -> bool:
        return self.rubric.has_advantages

    def _format_dataset(self, rows):
        out = []
        for i, r in enumerate(rows):
            r = dict(r)
            r.setdefault("example_id", i)
            if "prompt" not in r:
                sp = self.system_prompt
                msgs = [{"role": "system", "content": sp}] if sp else []
                msgs += list(self.few_shot or []) + [{"role": "user", "content": r.pop("question")}]
                r["prompt"] = msgs
            elif self.system_prompt is not None and r["prompt"][0].get("role") != "system":
                r["prompt"] = [{"role": "system", "content": self.system_prompt}, *r["prompt"]]
            out.append(r)
        return out

    def build_dataset(self):
        if self.dataset is not None:
            return self.dataset
        if self.dataset_source is None:
            return None
        self.dataset = self._format_dataset(self.dataset_source())
        return self.dataset

    def build_eval_dataset(self):
        if self.eval_dataset is not None:
            return self.eval_dataset
        if self.eval_dataset_source is None:
            return None
        self.eval_dataset = self._format_dataset(self.eval_dataset_source())
        return self.eval_dataset

    def get_dataset(self, n: int = -1, seed=None):
        self.build_dataset()
        if self.dataset is None:
            raise ValueError("dataset is not set")
        return self.dataset[:n] if n > 0 else self.dataset

    def get_eval_dataset(self, n: int = -1, seed=None):
        self.build_eval_dataset()
        if self.eval_dataset is None:
            return self.get_dataset(n, seed)
        return self.eval_dataset[:n] if n > 0 else self.eval_dataset

    def add_rubric(self, rubric) -> None:
        if isinstance(self.rubric, vf.RubricGroup):
            self.rubric.rubrics.append(rubric)
        else:
            self.rubric = vf.RubricGroup(rubrics=[self.rubric, rubric])
