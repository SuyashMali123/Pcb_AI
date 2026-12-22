"""pcb-ai command line.

    # where is the package drawing in this datasheet?
    python -m pcbai find-page datasheet.pdf --package QFN --pins 32 --body 5x5 --pitch 0.5

    # parameters (JSON) -> KiCad footprint, checked with kicad-cli if KiCad is installed
    python -m pcbai footprint params.json --out build/footprints

    # regenerate a package from the dataset by name (handy as a template)
    python -m pcbai footprint --from-dataset QFN-32-1EP_5x5mm_P0.5mm_EP3.1x3.1mm --out build/fp
    python -m pcbai footprint --from-dataset QFN-32-1EP_5x5mm_P0.5mm_EP3.1x3.1mm --dump > params.json

params.json format:
    {"family": "no_lead", "name": "MyChip_QFN-32", "datasheet": "https://...",
     "params": {"device_type": "QFN", "num_pins_x": 8, "num_pins_y": 8,
                "pitch": 0.5, "body_size_x": {"nominal": 5.0, "tolerance": 0.1}, ...}}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pcbai.footprint import SUPPORTED_FAMILIES, FootprintError, generate_footprint
from pcbai.kicad import check_footprint_library, kicad_cli_command
from pcbai.pagefind import PackageHint, rank_pages

DATASET = Path("data/processed/footprint_params.jsonl")


def parse_body(text: str | None) -> tuple[float | None, float | None]:
    if not text:
        return None, None
    parts = text.lower().replace("mm", "").split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("--body must look like 5x5 or 4.9x6.0")
    return float(parts[0]), float(parts[1])


def cmd_find_page(args: argparse.Namespace) -> int:
    body_x, body_y = parse_body(args.body)
    hint = PackageHint(args.package, args.pins, body_x, body_y, args.pitch)
    ranked = rank_pages(args.pdf, hint)
    for item in ranked[: args.top]:
        print(f"page {item.page:>4}  score {item.score:6.2f}  {', '.join(item.reasons[:8])}")
    return 0


def load_from_dataset(name: str) -> dict:
    if not DATASET.exists():
        sys.exit(f"{DATASET} not found: run python -m data_pipeline.collect_footprint_params")
    for line in DATASET.open(encoding="utf-8"):
        record = json.loads(line)
        if record["name"] == name or record["id"] == name:
            return {"family": record["family"], "name": record["name"], "params": record["params"]}
    sys.exit(f"{name!r} not in dataset")


def cmd_footprint(args: argparse.Namespace) -> int:
    if args.from_dataset:
        job = load_from_dataset(args.from_dataset)
    elif args.params:
        job = json.loads(args.params.read_text(encoding="utf-8"))
    else:
        sys.exit("give a params.json file or --from-dataset NAME")

    if args.dump:
        print(json.dumps(job, indent=2))
        return 0

    family = job.get("family")
    if family not in SUPPORTED_FAMILIES:
        sys.exit(f"family must be one of {sorted(SUPPORTED_FAMILIES)}, got {family!r}")
    try:
        result = generate_footprint(family, job["params"], args.out,
                                    datasheet=job.get("datasheet"), name=job.get("name"))
    except FootprintError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for path in result.files:
        print(f"wrote {path}")
    for warning in result.warnings:
        print(f"generator: {warning}", file=sys.stderr)

    if args.no_check:
        return 0
    if kicad_cli_command() is None:
        print("note: KiCad not found, skipped the kicad-cli load check", file=sys.stderr)
        return 0
    status = 0
    for pretty in sorted({p.parent for p in result.files}):
        ok, log = check_footprint_library(pretty)
        print(f"kicad-cli check {pretty.name}: {'OK' if ok else 'FAILED'} ({log.splitlines()[0]})")
        if not ok:
            print(log, file=sys.stderr)
            status = 1
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pcbai", description="pcb-ai tools")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("find-page", help="rank datasheet pages by how likely they hold the package drawing")
    p.add_argument("pdf", type=Path)
    p.add_argument("--package", help="package type, e.g. QFN, SOIC, TSSOP, BGA")
    p.add_argument("--pins", type=int)
    p.add_argument("--body", help="body size in mm, e.g. 5x5")
    p.add_argument("--pitch", type=float)
    p.add_argument("--top", type=int, default=5)
    p.set_defaults(func=cmd_find_page)

    p = sub.add_parser("footprint", help="package parameters -> .kicad_mod (KiCad 9+)")
    p.add_argument("params", type=Path, nargs="?", help="params.json")
    p.add_argument("--from-dataset", metavar="NAME", help="use a package from the dataset")
    p.add_argument("--out", type=Path, default=Path("build/footprints"))
    p.add_argument("--dump", action="store_true", help="print the params JSON instead of generating")
    p.add_argument("--no-check", action="store_true", help="skip the kicad-cli load check")
    p.set_defaults(func=cmd_footprint)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
