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

Scheduling settings of the config (mode, over_request, version lag) do not apply here. No model is
saved. `step_times.jsonl` gets the wall time of every step as it ends, so a stopped run keeps it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PILOT = "experiments/multilingual-rl/code"


def dist() -> tuple[int, int]:
    """(rank, world size) as torchrun sets them; (0, 1) without it."""
    return int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))


def grpo_kwargs(cfg, out: Path, rank: int = 0, world: int = 1) -> dict:
    """`GRPOConfig` arguments: the pilot's, with the sizes of the turbo-rl config."""
    t, r = cfg.train, cfg.rollout
    completions = r.prompts_per_step * r.group_size
    if completions % (t.micro_batch * world):
        raise SystemExit("prompts_per_step * group_size must be a multiple of "
                         "micro_batch * number of GPUs")
    if cfg.model.dtype != "bf16":
        raise SystemExit("the TRL side runs in bf16 only")
    return dict(
        output_dir=str(out / "ckpt"),
        seed=cfg.run.seed,
        max_steps=cfg.run.steps,
        learning_rate=t.learning_rate,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=t.warmup_steps,
        max_grad_norm=t.max_grad_norm,
        epsilon=t.clip_epsilon,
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
        bf16=True,
        gradient_checkpointing=cfg.model.gradient_checkpointing,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
    )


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
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    sys.path.insert(0, str(a.taskgen / PILOT))
    from train_grpo import arm_rows, make_reward_func, write_rows

    rows = arm_rows("multi", cfg.tasks.train_tasks, cfg.tasks.items_per_task,
                    cfg.tasks.problem_seed, cfg.tasks.min_level)
    rank, world = dist()
    a.out.mkdir(parents=True, exist_ok=True)
    rewards = a.out / ("rewards.jsonl" if rank == 0 else f"rewards_rank{rank}.jsonl")
    rewards.unlink(missing_ok=True)
    if rank == 0:
        (a.out / "step_times.jsonl").unlink(missing_ok=True)
        sha = write_rows(rows, a.out / "train_rows.jsonl")
        print(f"train_rows_sha256={sha} rows={len(rows)} gpus={world}", flush=True)

    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    data = Dataset.from_list([{"prompt": r["prompt"],
                               "info_json": json.dumps(r["info"], sort_keys=True)} for r in rows])
    reward = make_reward_func(rewards, cfg.rewards.format_bonus,
                              cfg.rollout.max_new_tokens, cfg.rewards.min_working_chars)
    reward = guard_identical_groups(reward, cfg.rollout.group_size)
    callbacks = [step_timer(a.out / "step_times.jsonl")] if rank == 0 else []
    trainer = GRPOTrainer(model=a.model, args=GRPOConfig(**grpo_kwargs(cfg, a.out, rank, world)),
                          train_dataset=data, reward_funcs=reward, peft_config=lora_config(cfg),
                          callbacks=callbacks)
    trainer.train()
    if rank == 0:
        (a.out / "log_history.json").write_text(
            json.dumps(trainer.state.log_history, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
