"""Mechanical check of the assembled board, from the STEP file KiCad exports.

Every component in the STEP is named by its reference designator and placed where it sits on the
board, so the check reads heights and solids straight from it (no model paths to resolve):

  * the height of each part above the top side and below the bottom side, against the limits in
    the spec (mechanical.max_height_top_mm / max_height_bottom_mm);
  * parts with no 3D model (nothing in the STEP): they cannot be checked and show up in the
    3D view as bare footprints;
  * with an enclosure (mechanical.enclosure: a STEP file, mechanical.board_at_mm: where the
    board's lower-left bottom corner sits in the enclosure's coordinates, optional
    mechanical.board_rotate_deg about z), every part and the board itself are intersected with
    the enclosure's solids: any overlap is an error, anything closer than
    mechanical.clearance_mm (default 0.5) a warning.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

CLEARANCE_MM = 0.5          # default gap wanted between the assembly and the enclosure
OVERLAP_MM3 = 0.01          # smaller common volumes are modelling noise (touching faces)


@dataclass
class Mech:
    thickness: float = 0.0
    origin: tuple[float, float] = (0.0, 0.0)         # board's lower-left corner in the STEP (x, y)
    size: tuple[float, float] = (0.0, 0.0)
    heights: dict[str, tuple[str, float]] = field(default_factory=dict)    # ref -> (side, mm)
    no_model: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    enclosure: dict = field(default_factory=dict)

    def tallest(self, side: str) -> tuple[str, float] | None:
        items = [(r, h) for r, (s, h) in self.heights.items() if s == side]
        return max(items, key=lambda t: t[1]) if items else None


def read_step(path: Path):
    """{name: shape} of the top-level components of an assembly STEP, with their placement."""
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDF import TDF_Label, TDF_LabelSequence
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_DocumentTool
    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    if reader.ReadFile(str(path)) != 1:            # IFSelect_RetDone
        raise ValueError(f"cannot read {path}")
    reader.Transfer(doc)
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def name(label) -> str:
        attr = TDataStd_Name()
        return attr.Get().ToExtString() if label.FindAttribute(TDataStd_Name.GetID_s(), attr) else ""
    free = TDF_LabelSequence()
    tool.GetFreeShapes(free)
    out: dict[str, object] = {}
    for i in range(1, free.Length() + 1):
        top = free.Value(i)
        comps = TDF_LabelSequence()
        tool.GetComponents_s(top, comps)
        if comps.Length() == 0:
            out[name(top) or f"shape{i}"] = tool.GetShape_s(top)
        for k in range(1, comps.Length() + 1):
            c = comps.Value(k)
            nm = name(c)
            if not nm or nm.startswith("=>"):
                ref = TDF_Label()
                nm = name(ref) if tool.GetReferredShape_s(c, ref) else nm
            key, n = nm or f"part{k}", 2
            while key in out:
                key, n = f"{nm}#{n}", n + 1
            out[key] = tool.GetShape_s(c)
    return out


def _box(shape) -> tuple[float, float, float, float, float, float]:
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    b = Bnd_Box()
    BRepBndLib.Add_s(shape, b, True)
    return b.Get()


def _volume(shape) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    return abs(g.Mass())


def _board_name(names: list[str], refs: set[str]) -> str | None:
    cands = [n for n in names if n not in refs and ("PCB" in n.upper() or "BOARD" in n.upper())]
    return cands[0] if cands else None


def check(step: Path, refs: dict[str, str], mech: dict | None = None, thickness: float = 1.6,
          expect: set[str] | None = None) -> Mech:
    """refs: every footprint on the board -> 'top'/'bottom'. expect: the footprints that name a 3D
    model (None: all but fiducials, holes and test points); one of them missing from the STEP means
    its model file is not in the library."""
    mech = mech or {}
    shapes = read_step(step)
    m = Mech(thickness=thickness)
    board = _board_name(list(shapes), set(refs))
    if board:
        x0, y0, z0, x1, y1, z1 = _box(shapes[board])
        m.origin, m.size = (x0, y0), (round(x1 - x0, 2), round(y1 - y0, 2))
        zb = z0                   # the exported body is the dielectric only: parts sit on the stack-up
        zt = z0 + max(thickness, z1 - z0)
    else:
        zb, zt = 0.0, thickness
    for ref, side in refs.items():
        shp = shapes.get(ref)
        if shp is None:
            if (ref in expect) if expect is not None else not ref.startswith(("FID", "H", "TP", "MH", "NT")):
                m.no_model.append(ref)
            continue
        x0, y0, z0, x1, y1, z1 = _box(shp)
        h = (z1 - zt) if side == "top" else (zb - z0)
        m.heights[ref] = (side, round(max(0.0, h), 2))
    for side, key in (("top", "max_height_top_mm"), ("bottom", "max_height_bottom_mm")):
        lim = mech.get(key)
        if lim is None:
            continue
        over = sorted(((r, h) for r, (s, h) in m.heights.items() if s == side and h > float(lim)),
                      key=lambda t: -t[1])
        if over:
            m.problems.append(f"mechanical: {', '.join(f'{r} {h} mm' for r, h in over)} above the {side} "
                              f"height limit of {lim} mm")
    if m.no_model:
        m.warnings.append(f"mechanical: no 3D model for {', '.join(sorted(m.no_model))} (the footprint names "
                          "a model file the library does not have): their height and fit are not checked")
    if mech.get("enclosure"):
        _enclosure(m, shapes, board, refs, mech, step.parent)
    return m


def _placed(shape, origin: tuple[float, float], zb: float, at: list, rot_deg: float):
    """Shape moved from the STEP's frame into the enclosure's: the board's lower-left bottom
    corner to `at`, turned by rot_deg about z there."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
    t1 = gp_Trsf()
    t1.SetTranslation(gp_Vec(-origin[0], -origin[1], -zb))
    t2 = gp_Trsf()
    t2.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), math.radians(rot_deg))
    t3 = gp_Trsf()
    t3.SetTranslation(gp_Vec(float(at[0]), float(at[1]), float(at[2])))
    trsf = t3.Multiplied(t2).Multiplied(t1)
    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


def _enclosure(m: Mech, shapes: dict, board: str | None, refs: dict, mech: dict, base: Path) -> None:
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    path = Path(mech["enclosure"])
    if not path.is_absolute():
        path = (base / path) if (base / path).exists() else path.resolve()
    if not path.exists():
        m.problems.append(f"mechanical: enclosure {path} not found")
        return
    encl = list(read_step(path).values())
    at = list(mech.get("board_at_mm", [0, 0, 0]))
    rot = float(mech.get("board_rotate_deg", 0))
    clr = float(mech.get("clearance_mm", CLEARANCE_MM))
    zb = _box(shapes[board])[2] if board else 0.0
    hits, close, nearest = [], [], {}
    items = [(r, shapes[r]) for r in refs if r in shapes] + ([("board", shapes[board])] if board else [])
    eboxes = [(e, _box(e)) for e in encl]
    for ref, shp in items:
        moved = _placed(shp, m.origin, zb, at, rot)
        bx = _box(moved)
        for e, eb in eboxes:
            if any(bx[i] > eb[i + 3] + clr or eb[i] > bx[i + 3] + clr for i in range(3)):
                continue                                  # boxes apart by more than the clearance
            common = BRepAlgoAPI_Common(moved, e)
            vol = _volume(common.Shape()) if common.IsDone() else 0.0
            if vol > OVERLAP_MM3:
                hits.append((ref, round(vol, 2)))
                break
            dist = BRepExtrema_DistShapeShape(moved, e)
            if dist.IsDone():
                d = dist.Value()
                nearest[ref] = min(nearest.get(ref, 1e9), d)
                if d < clr:
                    close.append((ref, round(d, 2)))
                    break
    m.enclosure = {"file": str(path), "hits": hits, "close": close,
                   "nearest_mm": round(min(nearest.values()), 2) if nearest else None, "clearance_mm": clr}
    if hits:
        m.problems.append("mechanical: " + ", ".join(f"{r} ({v} mm^3)" for r, v in hits) +
                          f" run into the enclosure {path.name}")
    if close:
        m.warnings.append("mechanical: " + ", ".join(f"{r} {d} mm" for r, d in close) +
                          f" from the enclosure (wanted {clr} mm)")
