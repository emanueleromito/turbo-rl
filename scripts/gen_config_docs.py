"""Print the config key tables of docs/CONFIG.md from src/turbo_rl/config.py.

Walks the pydantic models from `Config` down. Type text and comments come from the source
(ast + tokenize), defaults from the models themselves. A field with no comment needs a line in
MEANINGS below; a MEANINGS line also replaces a comment that is too long for a table.

    python scripts/gen_config_docs.py            # print the tables
    python scripts/gen_config_docs.py --write    # replace the generated block in docs/CONFIG.md
    python scripts/gen_config_docs.py --check    # exit 1 when docs/CONFIG.md is out of date
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import sys
import tokenize
from pathlib import Path

from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from turbo_rl import config as cfg_mod  # noqa: E402

SOURCE = Path(cfg_mod.__file__)
DOC = ROOT / "docs" / "CONFIG.md"
BEGIN = "<!-- BEGIN GENERATED: python scripts/gen_config_docs.py --write -->"
END = "<!-- END GENERATED -->"

# Meanings for fields without a comment in config.py, or whose comment is too long for a table.
MEANINGS = {
    "mode": "`strict`: generate, then train, then sync. "
            "`carryover`: train while generation goes on",
    "run.name": "run directory name under `run.output_dir`",
    "run.seed": "run seed: request seeds, trainer init, and problems unless tasks.problem_seed",
    "run.steps": "number of optimizer steps",
    "run.output_dir": "parent directory of the run directory",
    "run.save_final": "write the trained model to `final/`; false for a speed run",
    "model.name": "Hugging Face model id",
    "model.dtype": "weights and compute dtype of engine and trainer",
    "model.gradient_checkpointing": "recompute activations in backward to save memory",
    "model.quantize": "QLoRA: trainer base in 4-bit NF4 (bitsandbytes, CUDA only), needs LoRA",
    "model.engine_quantized": "with quantize: the engine also serves the 4-bit base; "
                              "false serves the bf16/fp16 base",
    "model.lora.enabled": "train a LoRA adapter instead of all weights",
    "model.lora.rank": "LoRA rank",
    "model.lora.alpha": "LoRA alpha",
    "rollout.backend": "`vllm` (Linux, CUDA) or `hf` (plain transformers, also on CPU)",
    "rollout.group_size": "answers per prompt (GRPO group)",
    "rollout.prompts_per_step": "groups trained per step",
    "rollout.max_new_tokens": "answer token limit",
    "rollout.temperature": "sampling temperature; the trainer divides logits by it too",
    "rollout.over_request": "groups launched = ceil(prompts_per_step * this); "
                            "None = 1.25 strict, 1.5 carryover",
    "rollout.long_queue": "strict: cancelled prompts wait in a queue for a step of their own",
    "rollout.straggler_stop": "stop the last slow answers of a nearly finished group",
    "rollout.engine_memory_fraction": "share of GPU memory given to vLLM",
    "rollout.refill": "DAPO dynamic sampling: drop zero-advantage groups, launch new prompts",
    "rollout.refill_max_groups": "most zero-advantage groups dropped per step; "
                                 "None = 2 * prompts_per_step",
    "train.learning_rate": "AdamW learning rate",
    "train.clip_epsilon": "PPO clip range (both sides unless loss.clip_low/high are set)",
    "train.tail_fill": "strict: start training on finished groups while the last ones generate",
    "train.max_version_lag": "carryover: answers from weights more than this many versions "
                             "old are dropped and their prompts requeued",
    "train.carryover_drain": "carryover: running answers finish on the old weights "
                             "before the new ones load",
    "train.is_weight_cap": "cap of the decoupled-loss weight for lagged answers (carryover)",
    "train.max_grad_norm": "gradient norm clip",
    "train.train_zero_advantage": "also forward and backward zero-advantage answers, as TRL does",
    "tasks.source": "where problems and checkers come from",
    "tasks.held_out_tasks": "tasks used only in evaluation, never in training",
    "tasks.matched": "forces `selector: off`, so the problem order does not depend on answers",
    "tasks.selector": "`off`, `adaptive` (weights by solve share) "
                      "or `curriculum` (pass-rate gates)",
    "tasks.difficulty": "one level for all tasks or {task: level}; "
                        "rlvr_taskgen: 0 = default config, k = curriculum level k-1",
    "tasks.curriculum.pass_reward": "an answer passes when its reward is at least this",
    "loss.mismatch": "when the start agreement check fails: `stop`, `correct` "
                     "(importance weights), or `warn`",
    "loss.correction.level": "`sequence`: one weight for the whole answer; `token`: per token",
    "loss.correction.mode": "`truncate`: clamp w to [floor, cap] (TIS); "
                            "`mask`: w = 0 outside (MIS)",
    "loss.correction.cap": "upper bound of w",
    "loss.correction.floor": "lower bound of w (IcePop: token, mask, floor 0.5, cap 5.0)",
    "loss.aggregation": "`token`, `sequence`, `prompt`, or `fixed` (Dr.GRPO); see ARCHITECTURE",
    "loss.objective": "`clip` (PPO), `cispo`, or `sapo`",
    "loss.clip_high": "upper clip; None = train.clip_epsilon",
    "loss.sapo_tau_pos": "SAPO temperature for positive advantages",
    "loss.sapo_tau_neg": "SAPO temperature for negative advantages",
    "rewards.guards": "reward guards, applied in this order",
    "rewards.format_bonus": "reward added by the `format_bonus` guard",
    "rewards.min_working_chars": "`min_working`: shortest working text before the answer tag",
    "rewards.timeout_seconds": "checker timeout per answer; a timeout scores 0",
    "eval.every_steps": "evaluate every this many steps, and after the last step",
    "eval.seeds_per_task": "eval problems per task and language",
    "check.agreement_samples": "answers in the start agreement check",
    "check.agreement_max_gap": "largest mean |engine - trainer| log-prob gap allowed",
    "logging.wandb_project": "W&B project",
    "logging.wandb_entity": "W&B entity; None = your default",
    "logging.wandb_mode": "W&B mode",
    "logging.tensorboard": "write event files under `<run_dir>/tensorboard`",
    "logging.mlflow": "mirror steps.jsonl and eval.jsonl to MLflow",
    "logging.mlflow_experiment": "MLflow experiment name",
    "logging.gpu_peak_tflops": "one GPU's dense peak TFLOP/s for model.dtype; "
                               "adds `mfu` to summary.json",
    "cluster.launcher": "how workers start: `local`, `ssh`, `slurm`, or `external`",
    "cluster.hosts_file": "ssh: file with one host per line (`#` lines skipped)",
    "cluster.controller_port": "port workers connect to (cluster mode)",
    "cluster.checkpoint_every_steps": "write a checkpoint every this many steps",
    "cluster.max_restarts": "times the workers are relaunched from the last checkpoint "
                            "when one is lost",
    "control.enabled": "start the HTTP control endpoint (needs TURBO_RL_TOKEN)",
    "control.host": "address the endpoint binds",
    "control.port": "0 = any free port; the port taken is written to `<run_dir>/control.json`",
}


def _comments() -> dict[int, str]:
    """Line number -> comment text (without '#')."""
    out = {}
    for tok in tokenize.generate_tokens(io.StringIO(SOURCE.read_text(encoding="utf-8")).readline):
        if tok.type == tokenize.COMMENT:
            out[tok.start[0]] = tok.string.lstrip("#").strip()
    return out


def _fields() -> dict[str, dict[str, tuple[str, str]]]:
    """Class name -> field name -> (annotation text, comment)."""
    text = SOURCE.read_text(encoding="utf-8")
    lines = text.splitlines()
    comments = _comments()
    out: dict[str, dict[str, tuple[str, str]]] = {}
    for node in ast.parse(text).body:
        if not isinstance(node, ast.ClassDef):
            continue
        fields = {}
        for item in node.body:
            if not (isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)):
                continue
            line = item.lineno
            note = []
            if line in comments and lines[line - 1].lstrip()[:1] != "#":
                note.append(comments[line])  # inline comment
            else:
                above = []
                k = line - 1
                while k in comments and lines[k - 1].lstrip().startswith("#"):
                    above.insert(0, comments[k])
                    k -= 1
                note = above
            fields[item.target.id] = (ast.get_source_segment(text, item.annotation),
                                      " ".join(note))
        out[node.name] = fields
    return out


def _value(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_value(x)}" for k, x in v.items()) + "}"
    return str(v)


def _cell(s: str) -> str:
    return s.replace("|", "\\|")


def tables() -> str:
    src = _fields()
    sections: list[tuple[str, list[str]]] = []
    missing = []

    def walk(model: type[BaseModel], prefix: str) -> None:
        rows, subs = [], []
        for name, field in model.model_fields.items():
            key = f"{prefix}.{name}" if prefix else name
            ann = field.annotation
            if isinstance(ann, type) and issubclass(ann, BaseModel):
                subs.append((ann, key))
                continue
            type_text, comment = src[model.__name__][name]
            meaning = MEANINGS.get(key, comment)
            if not meaning:
                missing.append(key)
            rows.append(f"| `{key}` | `{_cell(type_text)}` | `{_cell(_value(field.default))}` "
                        f"| {_cell(meaning)} |")
        if rows:
            sections.append((prefix or "top level", rows))
        for sub, key in subs:
            walk(sub, key)

    walk(cfg_mod.Config, "")
    if missing:
        raise SystemExit(f"no comment in config.py and no MEANINGS entry: {missing}")
    out = []
    for title, rows in sections:
        out += [f"### {title}", "", "| Key | Type | Default | Meaning |", "|---|---|---|---|",
                *rows, ""]
    return "\n".join(out).rstrip() + "\n"


def generated_block(doc: str) -> str:
    start, end = doc.index(BEGIN) + len(BEGIN), doc.index(END)
    return doc[start:end].strip("\n") + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--write", action="store_true", help="update docs/CONFIG.md in place")
    p.add_argument("--check", action="store_true", help="exit 1 if docs/CONFIG.md is stale")
    a = p.parse_args()
    body = tables()
    if a.write or a.check:
        doc = DOC.read_text(encoding="utf-8")
        if a.check:
            if generated_block(doc) != body:
                raise SystemExit("docs/CONFIG.md is out of date: "
                                 "run python scripts/gen_config_docs.py --write")
            print("docs/CONFIG.md is up to date")
            return
        start, end = doc.index(BEGIN) + len(BEGIN), doc.index(END)
        DOC.write_text(doc[:start] + "\n\n" + body + "\n" + doc[end:], encoding="utf-8",
                       newline="\n")
        print(f"wrote {DOC.relative_to(ROOT)}")
    else:
        sys.stdout.write(body)
    print(f"sha256 {hashlib.sha256(body.encode()).hexdigest()}", file=sys.stderr)


if __name__ == "__main__":
    main()
