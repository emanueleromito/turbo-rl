"""TRL side of a speed comparison in a bigger setting: the pilot's tasks, prompts, reward and
hyperparameters (rlvr-taskgen `train_grpo.py`, imported and left unchanged), with the model, answer
limit, thinking mode, LoRA and engine share read from a turbo-rl config, so both sides share them.

    python scripts/train_trl.py configs/big_carryover.yaml --model /path/to/snapshot --out out/
    torchrun --nproc_per_node 2 scripts/train_trl.py ...   # two GPUs, same global batch

With N GPUs the global batch stays prompts_per_step * group_size, as turbo-rl splits it: gradient
accumulation is divided by N. Sampling is seeded by TRL: each GPU's vLLM engine gets its process
index as seed. No per-request seed is set: TRL sends each of a prompt's copies as its own request,
so a fixed request seed would make all answers of a group identical (it did in the first 4B run).
The reward function stops the run if every group of a batch is made of identical answers.
Only rank 0 writes train_rows, step_times and log_history; every rank writes its
own rewards file (rewards.jsonl on rank 0, rewards_rank<k>.jsonl on the others).

Scheduling settings of the config (mode, over_request) do not apply here. No model is saved.
`step_times.jsonl` gets the wall time of every step as it ends, so a stopped run keeps it, and
`baseline.json` names the baseline, for compare_efficiency.py.

`--baseline` picks the TRL setting (TRL 1.20.0):
- `colocate` (default): GRPOTrainer, vLLM in the training process, `loss_type="dapo"`;
- `sleep`: as colocate, with `vllm_enable_sleep_mode` (vLLM weights and KV cache leave the GPU while
  the trainer runs);
- `dapo`: as colocate, and rows whose advantage is 0 are not forwarded (a subclass of GRPOTrainer).
  With `loss_type="dapo"` they only add 0 to the loss sum, and the normalizer still counts their
  tokens, so the loss is the same as colocate's: this is turbo-rl's group skipping, which saves
  compute only;
- `async`: AsyncGRPOTrainer against a separate vLLM server, `max_staleness` from the config's
  `max_version_lag`. One trainer GPU only. Start the server first, on another GPU:

    python scripts/train_trl.py CONFIG --model SNAPSHOT --out OUT --baseline async --serve
    python scripts/train_trl.py CONFIG --model SNAPSHOT --out OUT --baseline async

  The async trainer differs from turbo-rl in ways TRL does not let us turn off: it drops
  zero-std groups (DAPO dynamic sampling) before the loss, so its normalizer leaves their tokens
  out; it packs rows by tokens (`token_budget` = micro_batch * max_model_len), so a step has at
  least prompts_per_step * group_size answers and often more (the log's `batch/samples_per_step`
  has the real count); it masks tokens whose engine/trainer ratio leaves [0.5, 5]; it has no
  `mask_truncated_completions`; advantages divide by std + 1e-8, not + 1e-4.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

PILOT = "experiments/multilingual-rl/code"
BASELINES = ("colocate", "sleep", "dapo", "async")
SERVER_PORT = 8000


def dist() -> tuple[int, int]:
    """(rank, world size) as torchrun sets them; (0, 1) without it."""
    return int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))


def _check(cfg, world: int) -> int:
    t, r = cfg.train, cfg.rollout
    completions = r.prompts_per_step * r.group_size
    if completions % (t.micro_batch * world):
        raise SystemExit("prompts_per_step * group_size must be a multiple of "
                         "micro_batch * number of GPUs")
    if cfg.model.dtype != "bf16":
        raise SystemExit("the TRL side runs in bf16 only")
    if cfg.model.quantize != "none":
        raise SystemExit("the TRL side has no QLoRA arm")
    return completions


def grpo_kwargs(cfg, out: Path, rank: int = 0, world: int = 1,
                baseline: str = "colocate") -> dict:
    """`GRPOConfig` arguments: the pilot's, with the sizes of the turbo-rl config."""
    if baseline not in ("colocate", "sleep", "dapo"):
        raise ValueError(f"grpo_kwargs is for the GRPOTrainer baselines, not {baseline}")
    t, r = cfg.train, cfg.rollout
    completions = _check(cfg, world)
    return dict(
        output_dir=str(out / "ckpt"),
        seed=cfg.run.seed,
        max_steps=cfg.run.steps,
        learning_rate=t.learning_rate,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=t.warmup_steps,
        max_grad_norm=t.max_grad_norm,
        epsilon=t.clip_epsilon,
        loss_type="dapo",  # TRL's default, written out: tokens summed, one normalizer per step
        per_device_train_batch_size=t.micro_batch,
        gradient_accumulation_steps=completions // (t.micro_batch * world),
        num_generations=r.group_size,
        max_completion_length=r.max_new_tokens,
        temperature=r.temperature,
        mask_truncated_completions="drop_truncated" in cfg.rewards.guards,
        shuffle_dataset=False,
        chat_template_kwargs={"enable_thinking": cfg.model.thinking},
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=r.engine_memory_fraction,
        vllm_max_model_length=cfg.model.max_model_len,
        vllm_enable_sleep_mode=baseline == "sleep",
        bf16=True,
        gradient_checkpointing=cfg.model.gradient_checkpointing,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
    )


def async_kwargs(cfg, out: Path, server_url: str) -> dict:
    """`AsyncGRPOConfig` arguments, as close to `grpo_kwargs` as the async trainer allows."""
    t, r = cfg.train, cfg.rollout
    completions = _check(cfg, 1)
    return dict(
        output_dir=str(out / "ckpt"),
        seed=cfg.run.seed,
        max_steps=cfg.run.steps,
        learning_rate=t.learning_rate,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=t.warmup_steps,
        max_grad_norm=t.max_grad_norm,
        epsilon=t.clip_epsilon,
        score_centering=False,  # the clipped objective, as turbo-rl and the colocate arm
        per_device_train_batch_size=t.micro_batch,
        gradient_accumulation_steps=completions // t.micro_batch,
        token_budget=t.micro_batch * cfg.model.max_model_len,
        num_generations=r.group_size,
        max_completion_length=r.max_new_tokens,
        temperature=r.temperature,
        chat_template_kwargs={"enable_thinking": cfg.model.thinking},
        max_staleness=t.max_version_lag,
        vllm_server_base_url=server_url,
        dtype="float32",  # fp32 weights under bf16 autocast, as turbo-rl's trainer
        bf16=True,
        gradient_checkpointing=cfg.model.gradient_checkpointing,
        remove_unused_columns=False,  # the reward needs info_json
        logging_steps=1,
        save_strategy="no",
        report_to="none",
    )


def serve_command(cfg, model: str, port: int = SERVER_PORT) -> tuple[list[str], dict]:
    """The vLLM server the async baseline talks to, as `trl vllm-serve` builds it, plus its
    environment. With LoRA the trainer pushes only the adapter; the server must hold
    max_staleness + 2 adapters (TRL checks this at start)."""
    from trl.scripts.vllm_serve import ScriptArguments, build_command

    args = ScriptArguments(model=model, port=port, dtype="bfloat16",
                           max_model_len=cfg.model.max_model_len)
    extra = ["--seed", str(cfg.run.seed)]
    env = {"VLLM_SERVER_DEV_MODE": "1"}
    if cfg.model.lora.enabled:
        extra += ["--enable-lora", "--max-lora-rank", str(cfg.model.lora.rank),
                  "--max-loras", str(cfg.train.max_version_lag + 2)]
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
    return build_command(args, extra), env


COMPLETION_KEYS = ("completion_ids", "completion_mask", "old_per_token_logps",
                   "sampling_per_token_logps", "sampling_mask", "ref_per_token_logps",
                   "tool_mask")


def drop_zero_advantage(inputs: dict) -> dict:
    """The rows of a GRPOTrainer micro-batch whose advantage is not 0, and the completion columns
    up to the last token in the loss. One row stays if all are 0, so every rank still runs a
    backward (DDP). Prompt columns are kept whole: they are left-padded, and trimming them would
    move positions."""
    import torch

    adv = inputs["advantages"]
    keep = (adv != 0) if adv.dim() == 1 else (adv != 0).any(1)
    if bool(keep.all()):
        rows = None
    else:
        if not bool(keep.any()):
            keep = torch.zeros_like(keep)
            keep[0] = True
        rows = keep.nonzero().squeeze(1)
    n = adv.shape[0]
    out = {}
    for k, v in inputs.items():
        if rows is not None and torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == n:
            v = v[rows]
        out[k] = v
    used = out["completion_mask"].any(0).nonzero()
    width = int(used.max()) + 1 if len(used) else 1
    if width < out["completion_mask"].shape[1]:
        for k in COMPLETION_KEYS:
            v = out.get(k)
            if torch.is_tensor(v) and v.dim() >= 2:
                out[k] = v[:, :width]
    return out


def skip_zero_advantage_trainer():
    from trl import GRPOTrainer

    class SkipZeroAdvantageGRPOTrainer(GRPOTrainer):
        """GRPOTrainer that does not forward rows with advantage 0 (the `dapo` baseline)."""

        def _compute_loss(self, model, inputs):
            return super()._compute_loss(model, drop_zero_advantage(inputs))

    return SkipZeroAdvantageGRPOTrainer


class PilotReward:
    """The pilot's reward, picklable: AsyncGRPOTrainer runs reward functions in a spawned child,
    which cannot take a closure. Built there on first call; a lock keeps the rewards file's lines
    whole, as the async trainer scores groups from several threads."""

    def __init__(self, taskgen: Path, log_path: Path, format_reward: float, max_len: int,
                 min_reasoning_chars: int):
        self.taskgen, self.log_path = str(taskgen), str(log_path)
        self.args = (format_reward, max_len, min_reasoning_chars)
        self._fn = self._lock = None

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in ("_fn", "_lock")}

    def __setstate__(self, state):
        self.__dict__.update(state, _fn=None, _lock=None)

    def __call__(self, prompts, completions, **kw):
        if self._lock is None:
            self._lock = threading.Lock()
        with self._lock:
            if self._fn is None:
                if str(Path(self.taskgen) / PILOT) not in sys.path:
                    sys.path.insert(0, str(Path(self.taskgen) / PILOT))
                from train_grpo import make_reward_func

                self._fn = make_reward_func(Path(self.log_path), *self.args)
            return self._fn(prompts=prompts, completions=completions, **kw)


def guard_identical_groups(reward, group_size: int):
    """Wrap a TRL reward function: raise if every group of the batch has identical answers."""

    def wrapped(prompts, completions, **kw):
        texts = [json.dumps(c, sort_keys=True) if not isinstance(c, str) else c
                 for c in completions]
        groups = [texts[i:i + group_size] for i in range(0, len(texts), group_size)]
        if group_size > 1 and groups and all(len(set(g)) == 1 for g in groups):
            raise RuntimeError(f"all {len(groups)} groups have {group_size} identical answers: "
                               "sampling is not varying within a group")
        return reward(prompts=prompts, completions=completions, **kw)

    wrapped.__name__ = getattr(reward, "__name__", "reward")
    return wrapped


def lora_config(cfg):
    if not cfg.model.lora.enabled:
        return None
    from peft import LoraConfig

    return LoraConfig(r=cfg.model.lora.rank, lora_alpha=cfg.model.lora.alpha,
                      target_modules="all-linear", task_type="CAUSAL_LM")


def step_timer(path: Path):
    from transformers import TrainerCallback

    class StepTimer(TrainerCallback):
        """One line per optimizer step: wall time since the previous one ended."""

        def on_train_begin(self, args, state, control, **kw):
            self.last = time.monotonic()

        def on_step_end(self, args, state, control, **kw):
            now = time.monotonic()
            with open(path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({"step": state.global_step,
                                    "step_time_s": now - self.last}) + "\n")
            self.last = now

    return StepTimer()


def main(argv=None) -> None:
    from turbo_rl.config import load_config

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--model", required=True, help="local snapshot of the config's model")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--taskgen", type=Path,
                    default=Path(__file__).resolve().parents[2] / "rlvr-taskgen")
    ap.add_argument("--baseline", choices=BASELINES, default="colocate")
    ap.add_argument("--server-url", default=f"http://localhost:{SERVER_PORT}",
                    help="async: the vLLM server")
    ap.add_argument("--serve", action="store_true",
                    help="async: start the vLLM server for this config (replaces this process)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.serve:
        if a.baseline != "async":
            raise SystemExit("--serve is for --baseline async")
        cmd, env = serve_command(cfg, a.model)
        print("serve:", " ".join(cmd), flush=True)
        os.execve(cmd[0], cmd, {**os.environ, **env})
    sys.path.insert(0, str(a.taskgen / PILOT))
    from train_grpo import arm_rows, make_reward_func, write_rows

    rows = arm_rows("multi", cfg.tasks.train_tasks, cfg.tasks.items_per_task,
                    cfg.tasks.problem_seed, cfg.tasks.min_level)
    rank, world = dist()
    if a.baseline == "async" and world > 1:
        raise SystemExit("the async baseline trains on one GPU (the server takes another)")
    a.out.mkdir(parents=True, exist_ok=True)
    rewards = a.out / ("rewards.jsonl" if rank == 0 else f"rewards_rank{rank}.jsonl")
    rewards.unlink(missing_ok=True)
    if rank == 0:
        (a.out / "step_times.jsonl").unlink(missing_ok=True)
        sha = write_rows(rows, a.out / "train_rows.jsonl")
        print(f"train_rows_sha256={sha} rows={len(rows)} gpus={world}", flush=True)
        (a.out / "baseline.json").write_text(json.dumps({"baseline": a.baseline}) + "\n",
                                             encoding="utf-8")

    import trl
    from datasets import Dataset

    data = Dataset.from_list([{"prompt": r["prompt"],
                               "info_json": json.dumps(r["info"], sort_keys=True)} for r in rows])
    callbacks = [step_timer(a.out / "step_times.jsonl")] if rank == 0 else []
    if a.baseline == "async":
        # scored one group per call, so the all-groups-identical guard does not apply
        reward = PilotReward(a.taskgen, rewards, cfg.rewards.format_bonus,
                             cfg.rollout.max_new_tokens, cfg.rewards.min_working_chars)
        trainer = trl.AsyncGRPOTrainer(
            model=a.model, args=trl.AsyncGRPOConfig(**async_kwargs(cfg, a.out, a.server_url)),
            train_dataset=data, reward_funcs=reward, peft_config=lora_config(cfg),
            callbacks=callbacks)
    else:
        reward = make_reward_func(rewards, cfg.rewards.format_bonus,
                                  cfg.rollout.max_new_tokens, cfg.rewards.min_working_chars)
        reward = guard_identical_groups(reward, cfg.rollout.group_size)
        cls = skip_zero_advantage_trainer() if a.baseline == "dapo" else trl.GRPOTrainer
        args = trl.GRPOConfig(**grpo_kwargs(cfg, a.out, rank, world, a.baseline))
        trainer = cls(model=a.model, args=args, train_dataset=data, reward_funcs=reward,
                      peft_config=lora_config(cfg), callbacks=callbacks)
    trainer.train()
    if rank == 0:
        (a.out / "log_history.json").write_text(
            json.dumps(trainer.state.log_history, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
