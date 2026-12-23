"""Evaluate model A, running locally, on the test split of the training set.

    PCBAI_MODEL=build/model-a/model-a.q8_0.gguf python -m tests.eval_model_a [--limit 50]

Uses the same prompts and scoring as the training notebook (pcbai/llm.py), so the numbers are
comparable with its eval.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pcbai.llm import LocalModel, new_report, score, summary  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/training/test.jsonl"))
    ap.add_argument("--model", help="default $PCBAI_MODEL")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--task", choices=("dims", "pins"))
    args = ap.parse_args()
    model = LocalModel(args.model) if args.model else LocalModel.from_env()
    if model is None:
        sys.exit("set PCBAI_MODEL or pass --model")
    samples = [json.loads(line) for line in args.data.open(encoding="utf-8")]
    if args.task:
        samples = [s for s in samples if s["task"] == args.task]
    if args.limit:
        samples = samples[: args.limit]
    report = new_report()
    t0 = time.time()
    for i, s in enumerate(samples, 1):
        msgs = s["messages"]
        answer = model.chat(msgs[:-1], max_tokens=1536 if s["task"] == "pins" else 512)
        ok = score(report, s["task"], answer, msgs[-1]["content"])
        print(f"[{i}/{len(samples)}] {s['task']} {'ok ' if ok else 'BAD'} {s['id'][:60]}", file=sys.stderr)
    report["summary"] = summary(report)
    report["seconds_per_sample"] = round((time.time() - t0) / max(1, len(samples)), 1)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
