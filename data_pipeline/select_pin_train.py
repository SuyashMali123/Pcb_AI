"""Pick KiCad stock symbols whose datasheets become pin-table *training* material.

Symbols in the evaluation sample (data/processed/pin_eval_sample.jsonl) and every symbol
sharing a datasheet with them are left out, so the evaluation stays honest. One symbol per
datasheet, at most --per-host per manufacturer site and --per-lib per library.

    python -m data_pipeline.select_pin_train --size 1200
    python -m data_pipeline.download_datasheets --params data/processed/pin_train_sample.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--symbols", type=Path, default=Path("data/processed/symbol_pins.jsonl"))
    ap.add_argument("--exclude", type=Path, default=Path("data/processed/pin_eval_sample.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/pin_train_sample.jsonl"))
    ap.add_argument("--size", type=int, default=1200)
    ap.add_argument("--per-host", type=int, default=150)
    ap.add_argument("--per-lib", type=int, default=40)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args(argv)

    recs = [json.loads(line) for line in args.symbols.open(encoding="utf-8")]
    held_out: set[str] = set()
    if args.exclude.exists():
        for line in args.exclude.open(encoding="utf-8"):
            held_out.update(json.loads(line)["datasheet_urls"])
    cand = [r for r in recs if r["datasheet_urls"]
            and r["datasheet_urls"][0].lower().split("?")[0].endswith(".pdf")
            and not set(r["datasheet_urls"]) & held_out
            and 3 <= len(r["pins"]) <= 100]
    random.seed(args.seed)
    random.shuffle(cand)
    host: Counter[str] = Counter()
    lib: Counter[str] = Counter()
    seen: set[str] = set()
    out = []
    for r in cand:
        url = r["datasheet_urls"][0]
        h = urlparse(url).netloc
        if url in seen or host[h] >= args.per_host or lib[r["library"]] >= args.per_lib:
            continue
        seen.add(url)
        host[h] += 1
        lib[r["library"]] += 1
        out.append(r)
        if len(out) >= args.size:
            break
    with args.out.open("w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps({**r, "datasheet_urls": [r["datasheet_urls"][0]]}) + "\n")
    print(f"wrote {len(out)} symbols ({len(lib)} libraries, {len(host)} sites) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
