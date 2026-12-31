from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunConfig(_Model):
    name: str = "example"
    seed: int = 0
    steps: int = 200
    output_dir: str = "runs"
    save_final: bool = True  # False: a speed run, the trained model is not written


class LoraConfig(_Model):
    enabled: bool = False
    rank: int = 32
    alpha: int = 64


class ModelConfig(_Model):
    name: str = "Qwen/Qwen3-0.6B"
    dtype: Literal["bf16", "fp16"] = "bf16"
    lora: LoraConfig = LoraConfig()
    revision: str | None = None  # hub commit sha
    max_model_len: int | None = None  # engine context length; None = model default
    gradient_checkpointing: bool = False
    thinking: bool = False  # chat template's thinking mode, where it has one
    # QLoRA: the trainer's base in 4-bit NF4 (bitsandbytes, CUDA only) under the LoRA adapter
    quantize: Literal["none", "nf4"] = "none"
    # with quantize: the engine serves the same 4-bit base (vLLM bitsandbytes), so the agreement
    # check still compares like with like; false serves the bf16/fp16 base, which adds the
    # quantization error to every engine-trainer gap
    engine_quantized: bool = True

    @model_validator(mode="after")
    def _qlora(self) -> ModelConfig:
        if self.quantize != "none" and not self.lora.enabled:
            raise ValueError("model.quantize needs model.lora.enabled: a 4-bit base is frozen")
        return self


class RolloutConfig(_Model):
    backend: Literal["vllm", "hf"] = "vllm"
    group_size: int = Field(8, ge=2)  # a group of one has advantage 0: nothing is learned
    prompts_per_step: int = Field(32, ge=1)
    max_new_tokens: int = 1024
    temperature: float = Field(1.0, gt=0)  # > 0: log-probs divide by it
    # resolved by Config: 1.25 strict, 1.5 carryover; below 1 a step waits forever
    over_request: float | None = Field(None, ge=1)
    long_queue: bool = True
    straggler_stop: bool = False
    engine_memory_fraction: float = 0.45
    # vLLM only: draft this many tokens by n-gram lookup in the request's own text; 0 = off
    speculative_ngram_tokens: int = 0
    # dynamic sampling (DAPO): drop groups with zero advantage and launch new prompts until the
    # step has prompts_per_step groups with signal
    refill: bool = False
    # zero-advantage groups dropped per step at most; past it they are trained on as without
    # refill, so a step always closes. None = 2 * prompts_per_step
    refill_max_groups: int | None = None


class TrainConfig(_Model):
    learning_rate: float = 1.0e-6
    clip_epsilon: float = 0.2
    tail_fill: bool = True
    max_version_lag: int = 1  # used in carryover mode only
    # carryover only: let the running answers finish on the old adapter before the new one
    # loads, so one adapter serves at a time (for when two adapters slow the engine)
    carryover_drain: bool = False
    is_weight_cap: float = 2.0
    warmup_steps: int = 0  # linear warm-up, then constant
    micro_batch: int | None = None  # completions per forward; None = the whole step
    # also cap a forward at rows x (longest prompt + longest answer) tokens; a longer row is alone
    micro_batch_tokens: int | None = Field(None, ge=1)
    max_grad_norm: float = 1.0
    # also forward and backward answers with zero advantage, as TRL does: same update, more work
    train_zero_advantage: bool = False


class CurriculumConfig(_Model):
    """Pass-rate curriculum (`tasks.selector: curriculum`). A group's pass rate is the share of
    its answers with reward >= `pass_reward`; a bucket is (task, difficulty, language)."""

    window: int = 16  # last groups per bucket whose pass rates are averaged
    min_groups: int = 8  # groups in the window before a bucket is gated or a task promoted
    easy: float = 0.9  # gate a bucket whose average pass rate is at least this
    hard: float = 0.0  # gate a bucket whose average pass rate is at most this
    readmit_after: int = 20  # steps a gated bucket waits; then it runs again with a new window
    pass_reward: float = 1.0
    promote: bool = False  # raise a task's difficulty by one when solved (difficulty >= 1 only)
    promote_at: float = 0.8  # pass rate over all the task's languages that promotes
    adaptive_weights: bool = True  # admitted buckets also get the adaptive selector's weight

    @model_validator(mode="after")
    def _check(self) -> CurriculumConfig:
        if not 1 <= self.min_groups <= self.window:
            raise ValueError("curriculum: need 1 <= min_groups <= window")
        if not 0 <= self.hard < self.easy <= 1:
            raise ValueError("curriculum: need 0 <= hard < easy <= 1")
        return self


class VerifiersConfig(_Model):
    """`tasks.source: verifiers`: one verifiers environment (tasks/verifiers_env.py)."""

    env: str | None = None  # env id for verifiers.load_environment, e.g. "dolci-ifeval-env"
    args: dict[str, Any] = {}  # keyword arguments of the env's load_environment
    task: str | None = None  # task name in logs and results; None = the env id
    language: str = "en"  # the language of the env's prompts
    holdout: int = 0  # no eval dataset: the last `holdout` training rows become the eval set
    allow_judge: bool = False  # judge rubrics call a model for every answer (cost, provenance)


class CorrectionConfig(_Model):
    """Importance weight w = pi_trainer / pi_engine on the sampled tokens, detached, used when
    `loss.mismatch` is `correct` (TRL 1.20.0 `vllm_importance_sampling_*`, whose defaults these
    are). `truncate` clamps w to [floor, cap] (TIS); `mask` sets it to 0 outside (MIS)."""
    level: Literal["token", "sequence"] = "sequence"  # sequence: w of the whole answer
    mode: Literal["truncate", "mask"] = "mask"
    cap: float | None = 3.0
    floor: float | None = None  # IcePop: token, mask, floor 0.5, cap 5.0


class LossConfig(_Model):
    """Loss variants. The defaults are the GRPO loss as before: TRL's `dapo` loss type."""
    # when the engine and the trainer disagree above check.agreement_max_gap at the start:
    # stop the run, correct with importance weights (loss.correction), or only warn
    mismatch: Literal["stop", "correct", "warn"] = "stop"
    correction: CorrectionConfig = CorrectionConfig()
    scale_rewards: Literal["group", "none"] = "group"  # none: r - group mean (Dr.GRPO)
    # token: mean over the step's tokens; sequence: per answer, then over answers; prompt: per
    # group, then over groups; fixed: sum over answers x rollout.max_new_tokens (Dr.GRPO)
    aggregation: Literal["token", "sequence", "prompt", "fixed"] = "token"
    objective: Literal["clip", "cispo", "sapo"] = "clip"
    clip_low: float | None = None  # None = train.clip_epsilon; DAPO Clip-Higher: 0.2 / 0.28
    clip_high: float | None = None
    cispo_cap: float = 5.0  # CISPO weight bound (TRL's default epsilon_high for cispo)
    sapo_tau_pos: float = 1.0
    sapo_tau_neg: float = 1.05
    overlong_buffer: int = 0  # DAPO overlong shaping over the last n tokens; 0 = off
    overlong_penalty: float = 1.0  # reward lost at the token limit
    length_penalty: float = 0.0  # reward lost per answer token, at most 1 (prime-rl `cost`)
    max_staleness: int | None = None  # carryover: answers more versions old leave the loss

    @model_validator(mode="after")
    def _check(self) -> LossConfig:
        c = self.correction
        if c.cap is not None and c.floor is not None and not c.floor < c.cap:
            raise ValueError("loss.correction.floor must be below loss.correction.cap")
        if c.mode == "mask" and c.cap is None and c.floor is None:
            raise ValueError("loss.correction mode mask needs a cap or a floor")
        for k in ("clip_low", "clip_high"):
            v = getattr(self, k)
            if v is not None and not 0 <= v:
                raise ValueError(f"loss.{k} must be >= 0")
        if self.overlong_buffer < 0 or self.length_penalty < 0:
            raise ValueError("loss.overlong_buffer and loss.length_penalty must be >= 0")
        if self.max_staleness is not None and self.max_staleness < 0:
            raise ValueError("loss.max_staleness must be >= 0")
        return self


class TasksConfig(_Model):
    source: str = "jsonl"  # `jsonl`, `verifiers`, or your own class: `my_tasks.py:MyTasks`
    args: dict[str, Any] = {}  # arguments of your own class
    languages: list[str] = ["en"]  # [all] = every language the source has
    held_out_tasks: list[str] = []
    train_tasks: list[str] | None = None  # None = every task of the source except held-out
    items_per_task: int = 1000  # problems per task per pass over the training set
    problem_seed: int | None = None  # None = run.seed
    difficulty: int | dict[str, int] = 0  # one for all tasks or {task: d}; the source defines it
    path: str | None = None  # jsonl: the training file
    matched: bool = False
    selector: Literal["off", "adaptive", "curriculum"] = "off"
    curriculum: CurriculumConfig = CurriculumConfig()
    verifiers: VerifiersConfig = VerifiersConfig()

    @field_validator("source")
    @classmethod
    def _known_source(cls, v: str) -> str:
        if v not in ("jsonl", "verifiers") and not all(v.rpartition(":")[::2]):
            raise ValueError(f"tasks.source {v!r}: use jsonl, verifiers, or path/to/file.py:Class")
        return v

    @field_validator("selector", mode="before")
    @classmethod
    def _yaml_off(cls, v: Any) -> Any:
        # YAML 1.1 loads an unquoted `off` as False (and `on` as True).
        if v is False:
            return "off"
        return v


class RewardsConfig(_Model):
    guards: list[str] = ["answer_tag", "format_bonus", "min_working", "drop_truncated"]
    format_bonus: float = 0.1
    min_working_chars: int = 50
    timeout_seconds: float = 5


class EvalConfig(_Model):
    every_steps: int = Field(50, gt=0)
    seeds_per_task: int = 100
    benchmarks: list[str] = []  # JSONL files (tasks/jsonl.py format)
    max_new_tokens: int | None = None  # None = rollout.max_new_tokens
    languages: list[str] | None = None  # None = tasks.languages
    at_start: bool = False  # also evaluate the base model (version 0) before the first step


class CheckConfig(_Model):
    agreement_samples: int = 64
    agreement_max_gap: float = 0.02


class LoggingConfig(_Model):
    wandb: bool = False  # mirror steps.jsonl and eval.jsonl to W&B
    wandb_project: str = "turbo-rl"
    wandb_entity: str | None = None
    wandb_mode: Literal["online", "offline"] = "online"
    tensorboard: bool = False  # event files under <run_dir>/tensorboard
    mlflow: bool = False
    mlflow_tracking_uri: str | None = None  # None = MLflow's own default
    mlflow_experiment: str = "turbo-rl"
    swanlab: bool = False  # mirror steps.jsonl and eval.jsonl to SwanLab
    swanlab_project: str = "turbo-rl"  # SwanLab project
    swanlab_workspace: str | None = None  # SwanLab workspace; None = your default
    swanlab_mode: Literal["online", "offline", "local"] = "online"  # SwanLab mode
    # one GPU's dense peak TFLOP/s for model.dtype, from its datasheet: summary.json then has `mfu`
    gpu_peak_tflops: float | None = None
    # answers of the first this many trained groups of each step go to samples.jsonl; 0 = off
    sample_groups: int = Field(0, ge=0)
    # the same for the first this many problems per task and language of each evaluation
    sample_eval_problems: int = Field(0, ge=0)
    sample_tokens: bool = False  # samples.jsonl also gets each answer's tokens and log-probs


class ClusterConfig(_Model):
    # external, skypilot: start no workers; they connect with the token in TURBO_RL_TOKEN
    # one line: scripts/gen_config_docs.py copies the type as written
    launcher: Literal["local", "ssh", "slurm", "ray", "kubernetes", "external", "skypilot"] = "local"  # noqa: E501
    hosts_file: str | None = None
    # external, ray, kubernetes, skypilot: how many workers, one per GPU;
    # skypilot: null = the task's GPUs
    workers: int | None = None
    controller_port: int = 5555
    # ray, kubernetes: the host name or address of this machine that workers connect to;
    # null = found automatically
    controller_address: str | None = None
    # kubernetes: YAML file with a `kind: Pod`; its first container becomes the worker
    pod_template: str | None = None
    checkpoint_every_steps: int = Field(50, gt=0)
    keep_checkpoints: int = 1  # newest files kept; 2 or more lets a resume skip a damaged one
    async_checkpoint: bool = False  # copy the state to the CPU, write it in a thread
    # also copy checkpoints under this address, for example s3://bucket/runs or gs://bucket/runs
    checkpoint_url: str | None = None
    # relaunch the workers and resume from the last checkpoint when one is lost, this many times
    max_restarts: int = 0
    # after a lost worker, keep trying to start the workers for this many seconds; 0 = one try
    restart_wait_seconds: float = Field(0, ge=0)


class ControlConfig(_Model):
    """Local HTTP endpoint for pause, resume, checkpoint, stop and a few config keys."""
    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 0  # 0 = any free port; the one taken is written to <run_dir>/control.json


class Config(_Model):
    run: RunConfig = RunConfig()
    model: ModelConfig = ModelConfig()
    mode: Literal["strict", "carryover"] = "strict"
    rollout: RolloutConfig = RolloutConfig()
    train: TrainConfig = TrainConfig()
    loss: LossConfig = LossConfig()
    tasks: TasksConfig = TasksConfig()
    rewards: RewardsConfig = RewardsConfig()
    eval: EvalConfig = EvalConfig()
    check: CheckConfig = CheckConfig()
    logging: LoggingConfig = LoggingConfig()
    cluster: ClusterConfig = ClusterConfig()
    control: ControlConfig = ControlConfig()

    @model_validator(mode="after")
    def _resolve(self) -> Config:
        if self.rollout.over_request is None:
            self.rollout.over_request = 1.5 if self.mode == "carryover" else 1.25
        if self.tasks.matched:  # the problems may not depend on the answers
            self.tasks.selector = "off"
        r = self.rollout
        if r.refill_max_groups is None:
            r.refill_max_groups = 2 * r.prompts_per_step
        if r.refill_max_groups < 0:
            raise ValueError("rollout.refill_max_groups must be >= 0")
        if self.tasks.source == "verifiers":
            # the env's rubric scores the whole reply; these guards assume <answer> tags
            tagged = [g for g in ("answer_tag", "format_bonus", "min_working")
                      if g in self.rewards.guards]
            if tagged:
                raise ValueError(f"tasks.source verifiers: remove the reward guards {tagged} "
                                 "(the env's rubric scores the whole reply), e.g. "
                                 "rewards.guards: [drop_truncated]")
        if self.model.quantize != "none" and self.rollout.backend == "hf":
            raise ValueError("model.quantize needs rollout.backend: vllm (the hf engine has no "
                             "4-bit path)")
        return self

    @model_validator(mode="after")
    def _check_loss(self) -> Config:
        if self.loss.overlong_buffer >= self.rollout.max_new_tokens:
            raise ValueError("loss.overlong_buffer must be below rollout.max_new_tokens")
        return self


def load_config(path: str | Path) -> Config:
    """Read a YAML config file, fill in the defaults and check it. An unknown key is an error."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return Config.model_validate(data)
