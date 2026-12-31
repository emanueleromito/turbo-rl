"""Evaluation: greedy decoding on evaluation seeds (>= 1e9) of the training and held-out tasks in
every configured language, plus each benchmark file. Each eval runs on one weight version. The
score is the checker's score of the `<answer>` tag text (0 without a tag) when `answer_tag` is in
`rewards.guards`, else of the whole stripped reply; no other guard applies.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from pathlib import Path

from turbo_rl.tasks.base import difficulty_of, eval_seeds, task_languages
from turbo_rl.tasks.jsonl import JsonlSource


def eval_sets(cfg, source, train_tasks: list[str]) -> list[tuple[str, object, list]]:
    """(split, source, problems) for the training tasks, the held-out tasks and each benchmark.
    Each task is evaluated at its training difficulty (`tasks.difficulty`)."""
    seeds = eval_seeds(cfg.eval.seeds_per_task)
    langs = cfg.eval.languages or cfg.tasks.languages

    def problems(tasks):
        return [source.build(t, s, lang, difficulty_of(cfg.tasks.difficulty, t)) for t in tasks
                for lang in task_languages(source, t, langs) for s in seeds]

    out = [("train_tasks", source, problems(train_tasks))]
    if cfg.tasks.held_out_tasks:
        out.append(("held_out", source, problems(cfg.tasks.held_out_tasks)))
    for path in cfg.eval.benchmarks:
        bench = JsonlSource(path)
        out.append((f"benchmark:{Path(path).stem}", bench, bench.problems()))
    return out


def sample_record(step: int, split: str | None, r, score: float | None, reward: float,
                  tokenizer=None) -> dict:
    """One line of samples.jsonl; `split` is None for a training answer. With a `tokenizer`, the
    line also has the answer's tokens and their log-probs."""
    out = {"step": step, "split": split, "task": r.problem.task, "seed": r.problem.seed,
           "language": r.problem.language, "text": r.text, "task_reward": score,
           "reward": reward, "tokens": len(r.token_ids), "finish_reason": r.finish_reason,
           "weight_version": r.version}
    if tokenizer is not None:
        # `tokens` is the answer length already, so the token texts need their own name
        out["token_texts"] = [tokenizer.decode([i]) for i in r.token_ids]
        out["logprobs"] = [round(lp, 4) for lp in r.logprobs]
    return out


async def evaluate(cfg, engine, pool, sets, step: int, version: int | None = None,
                   samples: list[dict] | None = None, tokenizer=None) -> list[dict]:
    """One row per (split, task, language): {step, weight_version, split, task, language, n,
    accuracy}. `version` is the weight version the engine serves; the caller loads no new
    weights until this returns, so every answer of one eval comes from that version.
    A `samples` list gets the records of the first `logging.sample_eval_problems` answers of
    each row."""
    max_new = cfg.eval.max_new_tokens or cfg.rollout.max_new_tokens
    rows = []
    gid = -1  # negative group ids never collide with training groups
    for split, source, problems in sets:
        jobs = []
        for p in problems:
            jobs.append(engine.generate(p, 1, gid, 0, greedy=True, max_new_tokens=max_new))
            gid -= 1
        answers = [g[0] for g in await asyncio.gather(*jobs)]
        items = [(p, a.text, a.finish_reason == "length") for p, a in zip(problems, answers)]
        scores = await asyncio.to_thread(pool.score, items, source)
        cells = defaultdict(list)
        for p, a, s in zip(problems, answers, scores):
            cell = cells[(p.task, p.language)]
            if samples is not None and len(cell) < cfg.logging.sample_eval_problems:
                # no guards in evaluation
                samples.append(sample_record(step, split, a, s, s, tokenizer))
            cell.append(s)
        rows += [{"step": step, "weight_version": version, "split": split, "task": t,
                  "language": lang, "n": len(v), "accuracy": sum(v) / len(v)}
                 for (t, lang), v in sorted(cells.items())]
    return rows


def split_means(rows: list[dict]) -> dict[str, float]:
    """Accuracy per split over all its problems."""
    acc = defaultdict(lambda: [0.0, 0])
    for r in rows:
        acc[r["split"]][0] += r["accuracy"] * r["n"]
        acc[r["split"]][1] += r["n"]
    return {k: s / n for k, (s, n) in acc.items()}
