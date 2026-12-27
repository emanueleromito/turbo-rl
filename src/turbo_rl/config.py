from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator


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


class RolloutConfig(_Model):
    backend: Literal["vllm", "hf"] = "vllm"
    group_size: int = 8
    prompts_per_step: int = 32
    max_new_tokens: int = 1024
    temperature: float = 1.0
    over_request: float | None = None  # resolved by Config: 1.25 strict, 1.5 carryover
    long_queue: bool = True
    straggler_stop: bool = False
    engine_memory_fraction: float = 0.45
    # vLLM only: draft this many tokens by n-gram lookup in the request's own text; 0 = off
    speculative_ngram_tokens: int = 0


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
    max_grad_norm: float = 1.0
    # also forward and backward answers with zero advantage, as TRL does: same update, more work
    train_zero_advantage: bool = False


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
    source: Literal["rlvr_taskgen", "jsonl"] = "rlvr_taskgen"
    languages: list[str] = ["en", "it", "de"]  # [all] = every language the source has
    held_out_tasks: list[str] = []
    train_tasks: list[str] | None = None  # None = every task of the source except held-out
    items_per_task: int = 1000  # problems per task per pass over the training set
    problem_seed: int | None = None  # None = run.seed
    min_level: int = 2  # rlvr_taskgen: lowest template review level used
    # one for all tasks or {task: d}; rlvr_taskgen: 0 = default config, k = curriculum level k-1
    difficulty: int | dict[str, int] = 0
    path: str | None = None  # jsonl: the training file
    matched: bool = False
    selector: Literal["off", "adaptive"] = "off"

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
    every_steps: int = 50
    seeds_per_task: int = 100
    benchmarks: list[str] = []  # JSONL files (tasks/jsonl.py format)
    max_new_tokens: int | None = None  # None = rollout.max_new_tokens
    languages: list[str] | None = None  # None = tasks.languages


class CheckConfig(_Model):
    agreement_samples: int = 64
    agreement_max_gap: float = 0.02


class LoggingConfig(_Model):
    wandb: bool = False  # mirror steps.jsonl and eval.jsonl to W&B
    wandb_project: str = "turbo-rl"
    wandb_entity: str | None = None
    wandb_mode: Literal["online", "offline"] = "online"
    # one GPU's dense peak TFLOP/s for model.dtype, from its datasheet: summary.json then has `mfu`
    gpu_peak_tflops: float | None = None


class ClusterConfig(_Model):
    # external: start no workers; `workers` of them connect with the token in TURBO_RL_TOKEN
    launcher: Literal["local", "ssh", "slurm", "external"] = "local"
    hosts_file: str | None = None
    workers: int | None = None  # external only: how many workers to wait for
    controller_port: int = 5555
    checkpoint_every_steps: int = 50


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

    @model_validator(mode="after")
    def _resolve(self) -> Config:
        if self.rollout.over_request is None:
            self.rollout.over_request = 1.5 if self.mode == "carryover" else 1.25
        if self.tasks.matched:  # the problems may not depend on the answers
            self.tasks.selector = "off"
        return self

    @model_validator(mode="after")
    def _check_loss(self) -> Config:
        if self.loss.overlong_buffer >= self.rollout.max_new_tokens:
            raise ValueError("loss.overlong_buffer must be below rollout.max_new_tokens")
        return self


def load_config(path: str | Path) -> Config:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return Config.model_validate(data)
