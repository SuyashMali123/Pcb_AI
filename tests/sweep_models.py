"""Integration sweep: build footprint + STEP for every dataset package that has 3D data
and check each model (valid solids, on the board, centred, inside the courtyard).

    python tests/sweep_models.py [--params data/processed/footprint_params.jsonl] [--jobs 4]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pcbai.footprint import FootprintError, build_spec, generate_footprint, missing_3d_params  # noqa: E402
from pcbai.model3d import check_model  # noqa: E402


def run_one(record: dict) -> tuple[str, str, list[str]]:
    with tempfile.TemporaryDirectory(prefix="pcbai_sweep_") as tmp:
        out = Path(tmp)
        try:
            res = generate_footprint(record["family"], record["params"], out, name=record["name"], model=True)
        except FootprintError as exc:
            return record["id"], "generator_error", [str(exc).splitlines()[0]]
        except Exception as exc:  # noqa: BLE001
            return record["id"], "generator_error", [repr(exc)]
        problems: list[str] = []
        for fp in res.files:
            step = next((m for m in res.models if fp.stem.startswith(m.stem)), None)
            if step is None:
                problems.append(f"{fp.name}: no matching STEP")
                continue
            chk = check_model(step, fp)
            problems += [f"{fp.name}: {p}" for p in chk.problems]
        return record["id"], "ok" if not problems else "check_failed", problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", type=Path, default=Path("data/processed/footprint_params.jsonl"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--report", type=Path, default=Path("build/sweep_models.jsonl"))
    args = ap.parse_args()

    records = []
    skipped = Counter()
    for line in args.params.open(encoding="utf-8"):
        r = json.loads(line)
        try:
            spec = build_spec(r["params"])
        except FootprintError:
            skipped["bad_spec"] += 1
            continue
        if missing_3d_params(r["family"], spec):
            skipped["no_3d_data"] += 1
            continue
        records.append(r)
    if args.limit:
        records = records[: args.limit]
    print(f"{len(records)} packages with 3D data; skipped {dict(skipped)}", flush=True)

    counts: Counter[str] = Counter()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", encoding="utf-8") as rep, ProcessPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(run_one, r) for r in records]
        for i, fut in enumerate(as_completed(futures), 1):
            rid, status, problems = fut.result()
            counts[status] += 1
            rep.write(json.dumps({"id": rid, "status": status, "problems": problems}) + "\n")
            if status != "ok":
                print(f"[{status}] {rid}: {problems[:2]}", flush=True)
            if i % 50 == 0:
                print(f"... {i}/{len(records)} {dict(counts)}", flush=True)
    print("RESULT", dict(counts))
    return 0 if counts["ok"] == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
