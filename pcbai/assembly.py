"""Assembly files and checks for the board house (JLCPCB format), and an assembly map.

  * <name>-bom-jlc.csv: Comment, Designator, Footprint, LCSC Part # (grouped);
  * <name>-cpl-jlc.csv: Designator, Mid X, Mid Y, Layer, Rotation, in the Gerbers' frame
    (KiCad's page origin, y up). Mid X/Y is the part's centre: KiCad's anchor for SMD parts
    (the library puts it at the body centre) and the courtyard centre for through-hole parts
    (whose anchor is pin 1);
  * <name>_assembly.png: top and bottom, every part's outline and reference with pin 1 marked:
    compare it with the board house's placement preview before paying;
  * checks: BOM and placement list hold the same parts, no SMD part whose anchor is off its body
    centre, parts without a stock number.

Rotations are KiCad's (IPC-7351 zero orientation). The board house turns some packages to its
own reel orientation; spec `assembly: {rotations: {"<footprint regex>": degrees}}` adds a
correction where its preview shows one wrong.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

OFF_CENTRE_MM = 0.5      # SMD anchor this far from the body centre: the machine would place it off
NO_PART = ("FID", "TP", "H", "MH", "NT", "LOGO", "REF**")


@dataclass
class Assembly:
    files: list[Path] = field(default_factory=list)
    placed: int = 0
    smd: int = 0
    tht: int = 0
    bottom: list[str] = field(default_factory=list)
    off_centre: list[tuple[str, float]] = field(default_factory=list)
    no_stock: list[str] = field(default_factory=list)
    mismatch: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _assembled(row: dict) -> bool:
    return not (row["no_pos"] or row["dnp"] or row["pads"] == 0 or row["ref"].startswith(NO_PART)
                or not (row["smd"] or row["tht"]))


def _stock(part, rules: dict) -> str:
    if part is None:
        return ""
    if part.fields.get("LCSC"):
        return part.fields["LCSC"]
    for key, num in (rules or {}).items():
        val, _, pkg = str(key).partition("/")
        if key == part.ref or (val == part.value and (not pkg or pkg in part.footprint)):
            return str(num)
    return ""


def _rotation(row: dict, rot: float, corrections: dict) -> float:
    for pat, add in (corrections or {}).items():
        if re.search(pat, row["footprint"]):
            rot += float(add)
            break
    return round(rot % 360, 2)


def read_pos(path: Path | None) -> dict[str, tuple[float, float, float]]:
    """KiCad's own placement export (kicad-cli pcb export pos, csv): ref -> (x, y, rotation),
    already in the Gerbers' frame and with KiCad's bottom-side convention."""
    if not path or not Path(path).exists():
        return {}
    with Path(path).open(encoding="utf-8") as fh:
        return {r["Ref"]: (float(r["PosX"]), float(r["PosY"]), float(r["Rot"])) for r in csv.DictReader(fh)}


def write_jlc(rows: list[dict], circ, fab: Path, stem: str, cfg: dict | None = None,
              pos_csv: Path | None = None) -> Assembly:
    cfg = cfg or {}
    pos = read_pos(pos_csv)
    a = Assembly()
    fab.mkdir(parents=True, exist_ok=True)
    placed = [r for r in rows if _assembled(r)]
    a.placed = len(placed)
    cpl = fab / f"{stem}-cpl-jlc.csv"
    with cpl.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Designator", "Mid X", "Mid Y", "Layer", "Rotation"])
        for r in sorted(placed, key=lambda r: _natural(r["ref"])):
            px, py, rot = pos.get(r["ref"], (r["x"], -r["y"], r["rot"]))
            if r["smd"]:
                a.smd += 1
                off = ((r["body"][0] - r["x"]) ** 2 + (r["body"][1] - r["y"]) ** 2) ** 0.5
                if off > OFF_CENTRE_MM and r["pads"] > 2:
                    a.off_centre.append((r["ref"], round(off, 2)))
            else:                                # anchor is pin 1: shift to the body centre
                a.tht += 1
                px, py = px + (r["body"][0] - r["x"]), py - (r["body"][1] - r["y"])
            if r["side"] == "bottom":
                a.bottom.append(r["ref"])
            w.writerow([r["ref"], f"{px:.4f}mm", f"{py:.4f}mm", "Top" if r["side"] == "top" else "Bottom",
                        f"{_rotation(r, rot, cfg.get('rotations')):g}"])
    groups: dict[tuple, list[str]] = {}
    parts = getattr(circ, "parts", {}) if circ is not None else {}
    for r in placed:
        part = parts.get(r["ref"])
        if part is not None and part.in_bom is False:
            continue
        stock = _stock(part, cfg.get("lcsc"))
        comment = r["value"]
        mpn = part.fields.get("MPN") if part is not None else ""
        if mpn and mpn != comment:
            comment = f"{comment} ({mpn})"
        groups.setdefault((comment, r["footprint"], stock), []).append(r["ref"])
        if not stock:
            a.no_stock.append(r["ref"])
    bom = fab / f"{stem}-bom-jlc.csv"
    with bom.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Comment", "Designator", "Footprint", "LCSC Part #"])
        for (comment, fpn, stock), refs in sorted(groups.items(), key=lambda kv: _natural(kv[1][0])):
            w.writerow([comment, ",".join(sorted(refs, key=_natural)), fpn, stock])
    in_bom = {ref for refs in groups.values() for ref in refs}
    in_cpl = {r["ref"] for r in placed}
    a.mismatch = sorted((in_cpl ^ in_bom) - {r for r in in_cpl if parts.get(r) is not None
                                             and parts[r].in_bom is False}, key=_natural)
    a.files = [bom, cpl]
    if a.mismatch:
        a.problems.append(f"assembly: {', '.join(a.mismatch)} in only one of the BOM and the placement file")
    if a.off_centre:
        a.warnings.append("assembly: anchor off the body centre for " +
                          ", ".join(f"{r} ({d} mm)" for r, d in a.off_centre) +
                          ": check their position in the board house's placement preview")
    return a


def _natural(ref: str):
    m = re.match(r"([A-Za-z#]+)(\d*)", ref)
    return (m.group(1), int(m.group(2) or 0)) if m else (ref, 0)


POLAR = re.compile(r"^(D|LED)\d|CP_|Polarized|Tantal|Elec", re.I)


def polarized(row: dict) -> bool:
    """Orientation matters: three pads or more, diodes and LEDs, polarized capacitors."""
    return row["pads"] > 2 or bool(POLAR.search(row["ref"])) or bool(POLAR.search(row["footprint"]))


def assembly_map(rows: list[dict], board: dict, png: Path) -> Path | None:
    """Top and bottom view: outlines, references, pin 1 as a red dot where orientation matters
    (bottom seen from below)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
    except ImportError:
        return None
    x0, y0 = 100.0, 100.0
    w, h = float(board["width"]), float(board["height"])
    sides = ["top"] + (["bottom"] if any(r["side"] == "bottom" for r in rows) else [])
    fig, axes = plt.subplots(1, len(sides), figsize=(7.5 * len(sides), 7.5 * h / w + 1), squeeze=False)
    for ax, side in zip(axes[0], sides):
        flip = side == "bottom"

        def X(x):
            return (w - (x - x0)) if flip else (x - x0)
        ax.add_patch(Rectangle((0, 0), w, h, fill=False, lw=1.5, color="black"))
        for r in rows:
            if r["side"] != side or r["pads"] == 0:
                continue
            c = r["courtyard"]
            xa, xb = sorted((X(c[0]), X(c[2])))
            muted = not _assembled(r)
            ax.add_patch(Rectangle((xa, c[1] - y0), xb - xa, c[3] - c[1], fill=False, lw=0.6,
                                   color="0.6" if muted else "tab:blue"))
            ax.text((xa + xb) / 2, (c[1] + c[3]) / 2 - y0, r["ref"], ha="center", va="center",
                    fontsize=4.5, color="0.4" if muted else "black")
            if r["pin1"] and polarized(r) and not muted:
                ax.plot(X(r["pin1"][0]), r["pin1"][1] - y0, "o", ms=2.2, color="red")
        ax.set_xlim(-1, w + 1)
        ax.set_ylim(h + 1, -1)
        ax.set_aspect("equal")
        ax.set_title(f"{side} side" + (" (seen from below)" if flip else "") + ": red dot = pin 1 (parts with a polarity)",
                     fontsize=9)
        ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(png, dpi=220)
    plt.close(fig)
    return png
