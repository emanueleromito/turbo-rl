"""Which rlvr-taskgen difficulties build, per task: `tasks.difficulty` k is curriculum level k - 1.

    python scripts/check_difficulty.py [--language en] [--seed 42] [--tasks a,b]

Builds one problem per (task, difficulty 1..levels) in one language. Upstream curricula fail at
some levels for some tasks; this lists them. Prints a table of the failures and a JSON line,
and the SHA-256 of that JSON. Needs rlvr-taskgen installed; downloads nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json

from turbo_rl.tasks.rlvr_taskgen import RlvrTaskgenSource, levels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--language", default="en")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tasks", default=None, help="comma-separated; default: every default task")
    ap.add_argument("--min-level", type=int, default=2, help="template review level")
    args = ap.parse_args()
    source = RlvrTaskgenSource(args.min_level)
    tasks = args.tasks.split(",") if args.tasks else source.tasks()
    out = {"seed": args.seed, "language": args.language, "tasks": {}}
    for task in tasks:
        row = {"levels": levels(task), "fails": {}}
        for d in range(1, row["levels"] + 1):
            try:
                source.build(task, args.seed, args.language, d)
            except Exception as e:  # noqa: BLE001 - any failure of an upstream generator
                row["fails"][d] = f"{type(e).__name__}: {str(e)[:80]}"
        out["tasks"][task] = row
    print(f"{'task':28} levels  failing difficulties")
    for task, row in out["tasks"].items():
        fails = ",".join(map(str, row["fails"])) or "-"
        print(f"{task:28} {row['levels']:>6}  {fails}")
    line = json.dumps(out, sort_keys=True)
    print(line)
    print("sha256", hashlib.sha256(line.encode()).hexdigest())


if __name__ == "__main__":
    main()
