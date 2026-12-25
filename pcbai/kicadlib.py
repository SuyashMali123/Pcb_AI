"""Find KiCad's installed libraries and look parts up in them."""

from __future__ import annotations

import fnmatch
import glob
import os
import re
from functools import lru_cache
from pathlib import Path

ROOTS = [
    "~/.local/share/flatpak/runtime/org.kicad.KiCad.Library.{kind}/*/stable/*/files/{sub}",
    "/var/lib/flatpak/runtime/org.kicad.KiCad.Library.{kind}/*/stable/*/files/{sub}",
    "/usr/share/kicad/{sub}",
    "/usr/local/share/kicad/{sub}",
    "/Applications/KiCad/KiCad.app/Contents/SharedSupport/{sub}",
    "C:/Program Files/KiCad/*/share/kicad/{sub}",
]
ENV = {"symbols": ("KICAD10_SYMBOL_DIR", "KICAD9_SYMBOL_DIR"),
       "footprints": ("KICAD10_FOOTPRINT_DIR", "KICAD9_FOOTPRINT_DIR"),
       "3dmodels": ("KICAD10_3DMODEL_DIR", "KICAD9_3DMODEL_DIR")}


def _find(kind: str, sub: str) -> Path | None:
    for var in ENV[sub]:
        if os.environ.get(var) and Path(os.environ[var]).is_dir():
            return Path(os.environ[var])
    for pattern in ROOTS:
        hits = sorted(glob.glob(os.path.expanduser(pattern.format(kind=kind, sub=sub))))
        if hits:
            return Path(hits[-1])
    return None


def symbol_dir() -> Path | None:
    return _find("Symbols", "symbols")


def footprint_dir() -> Path | None:
    return _find("Footprints", "footprints")


def model_dir() -> Path | None:
    return _find("Packages3D", "3dmodels")


@lru_cache(maxsize=1)
def footprint_index() -> dict[str, Path]:
    """'Library:Footprint' -> .kicad_mod path for every installed footprint."""
    root = footprint_dir()
    out: dict[str, Path] = {}
    if root is None:
        return out
    for lib in root.glob("*.pretty"):
        for f in lib.glob("*.kicad_mod"):
            out[f"{lib.stem}:{f.stem}"] = f
    return out


def find_footprint(text: str) -> list[str]:
    """Footprints whose name contains `text` or matches it as a glob, shortest name first."""
    idx = footprint_index()
    if text in idx:
        return [text]
    pat = text if any(c in text for c in "*?[") else f"*{text}*"
    hits = [k for k in idx if fnmatch.fnmatch(k.lower(), pat.lower())]
    return sorted(hits, key=lambda k: (len(k), k))


# ordering-code package letters (Microchip "-I/SN", TI "DBV" ...) -> footprint name fragment
PACKAGE_CODES = [(r"/SN$|/SM$|-SN$", "SOIC"), (r"/ST$|/ST14$|PW$|PWR$", "TSSOP"), (r"/MS$|DGK", "MSOP"),
                 (r"/P$|/PG$", "DIP"), (r"/OT$|DBV", "SOT"), (r"/MC$|/MNY$|/MUY$", "DFN")]


def footprint_from_filters(filters: str, mpn: str = "", pins: int | None = None) -> tuple[str, str] | None:
    """Choose a footprint for a symbol without one from its footprint filters: the package named by
    the part number's ordering code if recognisable, otherwise the first surface-mount filter
    (SOIC before DIP). -> (footprint id, reason), or None."""
    pats = filters.split()
    if not pats:
        return None
    idx = footprint_index()
    want = next((frag for rx, frag in PACKAGE_CODES if re.search(rx, mpn.upper())), None)
    order = sorted(pats, key=lambda f: (want is None or want.lower() not in f.lower(),
                                        bool(re.search(r"DIP|THT|TO.?92|Horizontal|Vertical", f, re.I))))
    for pat in order:
        hits = [k for k in idx if fnmatch.fnmatch(k.split(":", 1)[1].lower(), pat.lower())
                and not re.search(r"handsolder|thermalvias|socket|lockingtab|clearance", k, re.I)
                and (pins is None or re.search(rf"-{pins}(?:-\d+EP)?(?:[_-]|$)", k.split(":", 1)[1]))]
        if hits:
            best = sorted(hits, key=lambda k: (len(k), k))[0]
            why = f"ordering code -> {want}" if want and want.lower() in pat.lower() else \
                  "first surface-mount package in the symbol's footprint filters"
            return best, why
    return None


def footprint_path(fp_id: str) -> Path:
    idx = footprint_index()
    if fp_id not in idx:
        raise KeyError(f"footprint {fp_id} not installed")
    return idx[fp_id]


def footprint_attrs(fp_id: str) -> set[str]:
    """Attributes of an installed footprint: smd, through_hole, exclude_from_bom, board_only, ..."""
    try:
        text = footprint_path(fp_id).read_text(encoding="utf-8")
    except (KeyError, OSError):
        return set()
    m = re.search(r"\(attr ([^)]*)\)", text)
    return set(m.group(1).split()) if m else set()


TOP_SYMBOL = re.compile(r'^\t\(symbol "([^"]+)"', re.M)


@lru_cache(maxsize=1)
def symbol_index() -> list[dict]:
    """Every symbol in the installed KiCad libraries: [{'id': 'Lib:Name', 'name': 'Name'}]."""
    root = symbol_dir()
    out: list[dict] = []
    if root is None:
        return out
    for f in sorted(root.glob("*.kicad_sym")):
        for name in TOP_SYMBOL.findall(f.read_text(encoding="utf-8")):
            out.append({"id": f"{f.stem}:{name}", "name": name, "library": f.stem})
    return out


def _name_matches(sym_name: str, mpn: str, optional_x: bool = False) -> int:
    """How well a library symbol name matches a manufacturer part number (0 = no)."""
    s, m = sym_name.upper(), mpn.upper()
    if s == m:
        return 100
    # KiCad uses 'x' for "any character" (STM32G0B1CBTx, SHT4x); ordering suffixes may follow
    any_ = ".?" if optional_x else "."
    pat = "".join(any_ if c == "X" and i > 2 else re.escape(c) for i, c in enumerate(s))
    if re.fullmatch(pat, m):
        return 90
    if re.match(pat + r"[-_/#A-Z0-9]{0,8}$", m):
        return 70 + min(len(s), 20) // 2
    if m.startswith(s) and len(s) >= 5:
        return 50 + min(len(s), 20)
    return 0


MICROCHIP_GRADE = re.compile(r"^([A-Z0-9]+?)(T?)(?:-[IEHV])?/([A-Z0-9]+)$", re.I)


def _microchip_form(mpn: str) -> str:
    """Microchip's PART[T]-GRADE/PKG ('ENC28J60-I/SS', 'ENC28J60T/SO') in KiCad's spelling
    ('ENC28J60-SS', 'x' standing for the optional tape-and-reel T)."""
    m = MICROCHIP_GRADE.match(mpn)
    return f"{m.group(1)}{m.group(2)}-{m.group(3)}" if m else ""


def find_symbol(mpn: str) -> list[tuple[int, str]]:
    """Library symbols for a part number: [(score, 'Library:Symbol')], best first."""
    alt = _microchip_form(mpn)
    scored = []
    for rec in symbol_index():
        sc = _name_matches(rec["name"], mpn)
        if not sc and alt:
            sc = _name_matches(rec["name"], alt, optional_x=True) - 5
        if sc > 0:
            scored.append((sc, rec["id"]))
    return sorted(scored, key=lambda t: (-t[0], t[1]))
