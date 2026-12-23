"""Integration sweep: rebuild KiCad stock symbols from their pin tables only, then
check the results (grid, stacking) and load every library with kicad-cli.

Stock libraries are read from the installed KiCad (Flatpak or native); nothing from
them is written into the repository.

    python tests/sweep_symbols.py [--libs 'MCU_*' 'Regulator_*'] [--out build/sweep_symbols]
"""

from __future__ import annotations

import argparse
import fnmatch
import glob
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pcbai.kicad import check_symbol_library  # noqa: E402
from pcbai.sexpr import find, find_all, loads  # noqa: E402
from pcbai.symbol import Pin, SymbolError, SymbolSpec, check_symbol_node, make_symbol, write_library  # noqa: E402

SEARCH = [
    os.path.expanduser("~/.local/share/flatpak/runtime/org.kicad.KiCad.Library.Symbols/*/stable/*/files/symbols"),
    "/var/lib/flatpak/runtime/org.kicad.KiCad.Library.Symbols/*/stable/*/files/symbols",
    "/usr/share/kicad/symbols",
]


def stock_dir() -> Path | None:
    for pattern in SEARCH:
        hits = sorted(glob.glob(pattern))
        if hits:
            return Path(hits[-1])
    return None


def stock_pins(sym: list, lib_syms: dict[str, list]) -> list[Pin]:
    """Pins of a stock symbol (following `extends`), as a plain pin table."""
    base = sym
    ext = find(sym, "extends")
    if ext:
        base = lib_syms.get(ext[1], sym)
    pins: list[Pin] = []
    for unit in find_all(base, "symbol"):
        for pin in find_all(unit, "pin"):
            pins.append(Pin(number=str(find(pin, "number")[1]), name=str(find(pin, "name")[1]), type=str(pin[1])))
    return pins


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--libs", nargs="*", default=["MCU_*", "Regulator_*", "Interface_*", "Sensor_*"])
    ap.add_argument("--out", type=Path, default=Path("build/sweep_symbols"))
    ap.add_argument("--no-kicad", action="store_true")
    args = ap.parse_args()

    src = stock_dir()
    if src is None:
        print("KiCad stock symbol libraries not found")
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    libs = sorted(p for p in src.glob("*.kicad_sym") if any(fnmatch.fnmatch(p.stem, g) for g in args.libs))
    for lib_path in libs:
        lib = loads(lib_path.read_text(encoding="utf-8"))
        syms = {s[1]: s for s in find_all(lib, "symbol")}
        nodes = []
        seen_tables: set[tuple] = set()
        for name, sym in syms.items():
            pins = stock_pins(sym, syms)
            if len(pins) < 3:
                continue
            table = tuple(sorted((p.number, p.name, p.type) for p in pins))
            if table in seen_tables:  # derived symbols with identical pinout
                continue
            seen_tables.add(table)
            nums = [p.number for p in pins]
            if len(nums) != len(set(nums)):
                counts["skipped_multi_unit_or_dup_numbers"] += 1
                continue
            try:
                node, layout, _warn = make_symbol(SymbolSpec(name=name, pins=pins))
            except SymbolError as exc:
                counts["rejected"] += 1
                reasons[str(exc)[:80]] += 1
                continue
            problems = check_symbol_node(node)
            if problems:
                counts["check_failed"] += 1
                for p in problems:
                    reasons[p.split(" at ")[0][:80]] += 1
                continue
            counts["ok"] += 1
            nodes.append(node)
        if nodes:
            out = args.out / f"{lib_path.stem}.kicad_sym"
            out.unlink(missing_ok=True)
            write_library(out, nodes)
            if not args.no_kicad:
                ok, log, _svgs = check_symbol_library(out)
                counts["kicad_libs_ok" if ok else "kicad_libs_failed"] += 1
                if not ok:
                    print("KiCad failed on", out, log[-500:])
        print(f"{lib_path.stem}: {dict(counts)}", flush=True)
    print("RESULT", dict(counts))
    for r, n in reasons.most_common(10):
        print(f"  {n:4d}  {r}")
    return 0 if counts["check_failed"] == 0 and counts["kicad_libs_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
