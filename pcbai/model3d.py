"""Checks for generated STEP models.

A 3D model is only useful if KiCad places it where the footprint is: it must load as
valid solids, sit on the board (z = 0 at the bottom), be centred on the footprint
origin and stay inside the courtyard. These checks need OpenCascade (cadquery-ocp,
installed with the generator's [3d] extra).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

LINE_RE = re.compile(
    r"\((?:fp_line|fp_rect)\s*\(start\s+(-?[\d.]+)\s+(-?[\d.]+)\)\s*\(end\s+(-?[\d.]+)\s+(-?[\d.]+)\)"
    r"(?:(?!\(fp_).)*?\(layer\s+\"F\.CrtYd\"\)",
    re.S,
)
POLY_PTS_RE = re.compile(
    r"\(fp_poly\s*\(pts((?:\s*\(xy\s+-?[\d.]+\s+-?[\d.]+\))+)\s*\)(?:(?!\(fp_).)*?\(layer\s+\"F\.CrtYd\"\)",
    re.S,
)
XY_RE = re.compile(r"\(xy\s+(-?[\d.]+)\s+(-?[\d.]+)\)")


@dataclass
class Box:
    xmin: float
    ymin: float
    zmin: float
    xmax: float
    ymax: float
    zmax: float

    @property
    def size(self) -> tuple[float, float, float]:
        return (self.xmax - self.xmin, self.ymax - self.ymin, self.zmax - self.zmin)


@dataclass
class ModelCheck:
    ok: bool
    box: Box | None = None
    solids: int = 0
    problems: list[str] = field(default_factory=list)


def courtyard_extent(kicad_mod: Path) -> tuple[float, float, float, float] | None:
    """(xmin, ymin, xmax, ymax) of the F.CrtYd graphics in KiCad coordinates (y down)."""
    text = kicad_mod.read_text(encoding="utf-8")
    xs: list[float] = []
    ys: list[float] = []
    for m in LINE_RE.finditer(text):
        x1, y1, x2, y2 = map(float, m.groups())
        xs += [x1, x2]
        ys += [y1, y2]
    for m in POLY_PTS_RE.finditer(text):
        for x, y in XY_RE.findall(m.group(1)):
            xs.append(float(x))
            ys.append(float(y))
    if not xs:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def step_box(step: Path) -> tuple[Box, int, bool]:
    """Bounding box, solid count and validity of a STEP file."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    reader = STEPControl_Reader()
    if reader.ReadFile(str(step)) != IFSelect_RetDone:
        raise ValueError(f"cannot read STEP file {step}")
    reader.TransferRoots()
    shape = reader.OneShape()
    bbox = Bnd_Box()
    bbox.SetGap(0.0)
    BRepBndLib.AddOptimal_s(shape, bbox, False, False)
    box = Box(*bbox.Get())
    solids = 0
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        solids += 1
        exp.Next()
    valid = BRepCheck_Analyzer(shape).IsValid()
    return box, solids, valid


def check_model(step: Path, kicad_mod: Path | None = None, tol: float = 0.05) -> ModelCheck:
    """Check a STEP model, and its fit to the footprint when one is given."""
    problems: list[str] = []
    try:
        box, solids, valid = step_box(step)
    except Exception as exc:  # unreadable file
        return ModelCheck(ok=False, problems=[str(exc)])
    if solids == 0:
        problems.append("no solids in STEP file")
    if not valid:
        problems.append("OpenCascade reports invalid geometry")
    if abs(box.zmin) > tol:
        problems.append(f"bottom of model at z={box.zmin:.3f} mm, expected 0 (on the board)")
    cx, cy = (box.xmin + box.xmax) / 2, (box.ymin + box.ymax) / 2
    if kicad_mod is not None:
        crt = courtyard_extent(kicad_mod)
        if crt is None:
            problems.append("footprint has no F.CrtYd courtyard")
        else:
            # STEP y points up, KiCad y points down: flip before comparing.
            mx0, mx1 = box.xmin, box.xmax
            my0, my1 = -box.ymax, -box.ymin
            if mx0 < crt[0] - tol or mx1 > crt[2] + tol or my0 < crt[1] - tol or my1 > crt[3] + tol:
                problems.append(
                    f"model ({mx0:.2f}..{mx1:.2f}, {my0:.2f}..{my1:.2f}) extends outside "
                    f"courtyard ({crt[0]:.2f}..{crt[2]:.2f}, {crt[1]:.2f}..{crt[3]:.2f})"
                )
            ccx, ccy = (crt[0] + crt[2]) / 2, (crt[1] + crt[3]) / 2
            if abs(cx - ccx) > 0.5 or abs(-cy - ccy) > 0.5:
                problems.append(f"model centre ({cx:.2f}, {-cy:.2f}) far from courtyard centre ({ccx:.2f}, {ccy:.2f})")
    return ModelCheck(ok=not problems, box=box, solids=solids, problems=problems)
