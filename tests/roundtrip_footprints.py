"""Integration check: regenerate every dataset package through pcbai.footprint and
compare with KiCad's own generator output for the same parts.

Not part of the unit tests (slow, needs the generator checkout). Run:

    # 1. reference output from the pinned generator
    (cd data/raw/kfg-kicad9/src/generators && for g in no_lead gullwing grid_array PLCC; do
        python generate.py -f /tmp/ref -g package/$g -j 8; done)
    # 2. compare
    python -m tests.roundtrip_footprints --ref /tmp/ref
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pcbai.footprint import SUPPORTED_FAMILIES, FootprintError, generate_footprint

VOLATILE = re.compile(r"\(uuid [^)]*\)|\(tstamp [^)]*\)")


def normalise(text: str) -> str:
    return VOLATILE.sub("", text)


def check(record: dict, ref: Path, work: Path) -> tuple[str, str]:
    out = work / record["id"].replace("/", "__")
    try:
        result = generate_footprint(record["family"], record["params"], out, name=record["name"])
    except FootprintError as exc:
        return "generator_error", str(exc).splitlines()[-1][:160]
    statuses = []
    for path in result.files:
        ref_path = ref / path.relative_to(out)
        if not ref_path.exists():
            statuses.append("no_reference")
        elif normalise(path.read_text()) == normalise(ref_path.read_text()):
            statuses.append("identical")
        else:
            statuses.append("different")
    for status in ("different", "no_reference", "identical"):
        if status in statuses:
            return status, ", ".join(p.name for p in result.files)
    return "empty", ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", type=Path, default=Path("data/processed/footprint_params.jsonl"))
    parser.add_argument("--ref", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()

    records = [json.loads(line) for line in args.params.open(encoding="utf-8")]
    records = [r for r in records if r["family"] in SUPPORTED_FAMILIES and not r["dimension_errors"]]
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda r: (r, *check(r, args.ref, Path(tmp))), records))

    counts = Counter(status for _, status, _ in results)
    print(f"checked {len(results)} packages: " + ", ".join(f"{k}={v}" for k, v in counts.most_common()))
    for record, status, detail in results:
        if status in ("generator_error", "different"):
            print(f"  {status:<16} {record['id']}: {detail}")
    return 0 if counts["generator_error"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
