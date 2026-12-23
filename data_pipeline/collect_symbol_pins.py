"""Collect pin tables from KiCad's stock symbol libraries.

One JSON record per symbol: library, name, datasheet URL, footprint, keywords, and the
pin table (number, name, electrical type, unit). Used to evaluate datasheet pin-table
extraction and as training data (datasheet pin table -> symbol).

The stock libraries come from the installed KiCad (Flatpak or native). They are
CC-BY-SA-4.0 with the KiCad library exception; the derived file keeps that licence and
stays in data/ (not committed).

    python -m data_pipeline.collect_symbol_pins [--out data/processed/symbol_pins.jsonl]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pcbai.sexpr import find, find_all, loads  # noqa: E402
from tests.sweep_symbols import stock_dir  # noqa: E402


def symbol_record(lib_name: str, sym: list, syms: dict[str, list]) -> dict:
    props = {p[1]: p[2] for p in find_all(sym, "property")}
    base = sym
    ext = find(sym, "extends")
    if ext and ext[1] in syms:
        base = syms[ext[1]]
        base_props = {p[1]: p[2] for p in find_all(base, "property")}
        props = {**base_props, **{k: v for k, v in props.items() if v}}
    pins = []
    for unit in find_all(base, "symbol"):
        # unit sub-symbols are named <name>_<unit>_<style>
        parts = str(unit[1]).rsplit("_", 2)
        unit_no = int(parts[1]) if len(parts) == 3 and parts[1].isdigit() else 0
        for pin in find_all(unit, "pin"):
            pins.append({
                "number": str(find(pin, "number")[1]),
                "name": str(find(pin, "name")[1]),
                "type": str(pin[1]),
                "unit": unit_no,
                "hidden": bool(find(pin, "hide")),
            })
    ds = props.get("Datasheet", "")
    return {
        "id": f"{lib_name}:{sym[1]}",
        "library": lib_name,
        "name": sym[1],
        "datasheet_urls": [ds] if ds.startswith("http") else [],
        "footprint": props.get("Footprint", ""),
        "description": props.get("Description", ""),
        "keywords": props.get("ki_keywords", ""),
        "pins": pins,
        "license": "CC-BY-SA-4.0 (KiCad library exception)",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("data/processed/symbol_pins.jsonl"))
    args = ap.parse_args(argv)
    src = stock_dir()
    if src is None:
        print("KiCad stock symbol libraries not found (install KiCad 9+)")
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with args.out.open("w", encoding="utf-8") as fh:
        for lib_path in sorted(src.glob("*.kicad_sym")):
            lib = loads(lib_path.read_text(encoding="utf-8"))
            syms = {s[1]: s for s in find_all(lib, "symbol")}
            for sym in syms.values():
                rec = symbol_record(lib_path.stem, sym, syms)
                if rec["pins"]:
                    fh.write(json.dumps(rec) + "\n")
                    n += 1
    print(f"wrote {n} symbols to {args.out} (from {src})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
