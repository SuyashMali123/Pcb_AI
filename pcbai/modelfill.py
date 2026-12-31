"""Fill in 3D models the installed KiCad library is missing.

Some stock footprints point at a STEP file that the installed 3D library does not ship
(VQFN-16 3x3 EP1.68, VQFN-24 4x4 EP2.5, Sensirion DFN-4, Hanrun HR911105A in KiCad 10.0).
Without one the board STEP has a hole there, the height check cannot see the part and the
enclosure check misses it. For each such model, in order:

1. the package is in KiCad's footprint generator data (data/raw/kfg-kicad9): build the real
   model (body, leads, pin-1 mark) with the generator's own CadQuery script;
2. otherwise a plain box over the footprint's fabrication outline, as tall as the spec part's
   `height_mm`, or the manufacturer's drawing (KNOWN_HEIGHTS), or for a QFN/DFN/SON/LGA 1.0 mm (the upper bound of those packages); the
   report says it is a placeholder;
3. otherwise (a connector, a module: no height known) nothing, and the report asks for
   `height_mm`.

The model goes to <project>/pcbai_lib/<Library>.3dshapes/<name>.step and the footprint's
model path is pointed at ${KIPRJMOD}/pcbai_lib/..., so KiCad's 3D viewer and STEP export
find it.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from pcbai.kicadlib import footprint_index, model_dir

PREFIX = "${KIPRJMOD}/pcbai_lib"
# Body heights read off manufacturers' drawings, for library footprints with no 3D model.
# footprint name -> (height above the PCB in mm, where the number comes from)
KNOWN_HEIGHTS = {
    "RJ45_Hanrun_HR911105A_Horizontal": (13.30, "HanRun HR911105A datasheet rev A/6, side view C = 13.30 mm "
                                                "(A 21.20 x B 16.00 mm body, +/-0.25)"),
    # ST's UFBGA 176+25 (A0E7 outline), the same package on every STM32 that offers it
    "UFBGA-201_10x10mm_Layout15x15_P0.65mm": (0.60, "ST DS10916 (STM32F745/746) Rev 5, Table 121 UFBGA 176+25: "
                                                     "A max 0.600 mm (typ 0.530), D x E 10.00 x 10.00 mm"),
}
NO_LEAD_HEIGHT_MM = 1.0              # QFN/DFN/SON/LGA: 0.55..1.0 mm; take the top as a safe bound
NO_LEAD_RE = re.compile(r"(?:^|[_-])(?:V|W|U|X|T)?(?:QFN|DFN|SON|LGA)", re.I)
MODEL_RE = re.compile(r'\(model\s+"([^"]+)"')
FOOTPRINT_RE = re.compile(r'\(footprint\s+"([^"]+)"')
REF_RE = re.compile(r'\(property\s+"Reference"\s+"([^"]+)"')
FAB_RE = re.compile(
    r"\((?:fp_line|fp_rect)\s*\(start\s+(-?[\d.]+)\s+(-?[\d.]+)\)\s*\(end\s+(-?[\d.]+)\s+(-?[\d.]+)\)"
    r"(?:(?!\(fp_).)*?\(layer\s+\"F\.Fab\"\)", re.S)
FAB_POLY_RE = re.compile(
    r"\(fp_poly\s*\(pts((?:\s*\(xy\s+-?[\d.]+\s+-?[\d.]+\))+)\s*\)(?:(?!\(fp_).)*?\(layer\s+\"F\.Fab\"\)", re.S)
XY_RE = re.compile(r"\(xy\s+(-?[\d.]+)\s+(-?[\d.]+)\)")


@dataclass
class Filled:
    made: dict[str, str] = field(default_factory=dict)      # model name -> "generator" | "box H mm"
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)          # filled from a datasheet drawing: no action


def resolve(path: str, project: Path) -> Path | None:
    """A footprint's model path with KiCad's variables expanded (None if one is unknown)."""
    lib = model_dir()

    def sub(m: re.Match) -> str:
        var = m.group(1)
        if var == "KIPRJMOD":
            return str(project)
        if re.fullmatch(r"KICAD\d*_3DMODEL_DIR", var):
            return os.environ.get(var) or (str(lib) if lib else m.group(0))
        return os.environ.get(var, m.group(0))
    out = re.sub(r"\$\{([^}]+)\}", sub, path)
    return None if "${" in out else Path(out)


def model_users(text: str) -> dict[str, tuple[str, list[str]]]:
    """model path -> (footprint id, [refs]) for every model in a .kicad_pcb text."""
    out: dict[str, tuple[str, list[str]]] = {}
    marks = sorted([(m.start(), "fp", m.group(1)) for m in FOOTPRINT_RE.finditer(text)] +
                   [(m.start(), "ref", m.group(1)) for m in REF_RE.finditer(text)] +
                   [(m.start(), "model", m.group(1)) for m in MODEL_RE.finditer(text)])
    fp, ref = "", ""
    for _pos, kind, val in marks:
        if kind == "fp":
            fp, ref = val, ""
        elif kind == "ref":
            ref = ref or val
        else:
            ent = out.setdefault(val, (fp, []))
            if ref and ref not in ent[1]:
                ent[1].append(ref)
    return out


def fab_extent(kicad_mod_text: str) -> tuple[float, float, float, float] | None:
    """(xmin, ymin, xmax, ymax) of the F.Fab outline in footprint coordinates (y down)."""
    xs, ys = [], []
    for m in FAB_RE.finditer(kicad_mod_text):
        x1, y1, x2, y2 = map(float, m.groups())
        xs += [x1, x2]
        ys += [y1, y2]
    for m in FAB_POLY_RE.finditer(kicad_mod_text):
        for x, y in XY_RE.findall(m.group(1)):
            xs.append(float(x))
            ys.append(float(y))
    if not xs or max(xs) - min(xs) < 0.2 or max(ys) - min(ys) < 0.2:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def generator_entry(name: str, generator_dir: Path) -> tuple[str, dict] | None:
    """(family, params) of a package the footprint generator knows by this exact name."""
    from pcbai.footprint import SUPPORTED_FAMILIES
    for family, sub in SUPPORTED_FAMILIES.items():
        for f in sorted((generator_dir / "data" / sub).glob("*.yaml")):
            if f.name.startswith("zz_") or name not in f.read_text(encoding="utf-8", errors="replace"):
                continue
            data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
            if isinstance(data.get(name), dict):
                params = dict(data[name])
                base = params.get("inherit")
                if base and isinstance(data.get(base), dict):
                    params = {**data[base], **params}
                return family, params
    return None


def build_with_generator(name: str, lib: str, dest: Path, generator_dir: Path) -> bool:
    from pcbai.footprint import FootprintError, generate_footprint, missing_3d_params
    ent = generator_entry(name, generator_dir)
    if ent is None or missing_3d_params(ent[0], ent[1]):
        return False
    params = dict(ent[1], name_equal_to_key=True)
    with tempfile.TemporaryDirectory(prefix="pcbai_model_") as tmp:
        try:
            res = generate_footprint(ent[0], params, Path(tmp), name=name, model=True, library=lib,
                                     generator_dir=generator_dir, timeout_s=300)
        except (FootprintError, OSError, TimeoutError):
            return False
        step = next((m for m in res.models if m.stem == name), res.models[0] if res.models else None)
        if step is None:
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(step, dest)
    return True


def build_box(extent: tuple[float, float, float, float], height: float, dest: Path) -> None:
    import cadquery as cq
    x0, y0, x1, y1 = extent
    # KiCad footprints have y down, models y up
    body = cq.Workplane("XY").box(x1 - x0, y1 - y0, height, centered=False).translate((x0, -y1, 0))
    dest.parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(body, str(dest))


def fill(pcb: Path, heights: dict[str, float] | None = None, generator_dir: Path | None = None) -> Filled:
    """Make the missing models of a board and repoint its footprints at them (edits pcb)."""
    from pcbai.footprint import DEFAULT_GENERATOR_DIR
    generator_dir = generator_dir or DEFAULT_GENERATOR_DIR
    heights = heights or {}
    project = pcb.parent
    text = pcb.read_text(encoding="utf-8")
    res = Filled()
    new_text = text
    for path, (fp_id, refs) in sorted(model_users(text).items()):
        real = resolve(path, project)
        if real is None or real.exists() or real.with_suffix(".wrl").exists():
            continue
        name = Path(path).stem
        lib = Path(path).parent.name.removesuffix(".3dshapes") or fp_id.split(":")[0]
        dest = project / "pcbai_lib" / f"{lib}.3dshapes" / f"{name}.step"
        how = ""
        height = next((float(heights[r]) for r in refs if r in heights), None)
        known = KNOWN_HEIGHTS.get(name) if height is None else None
        if known:
            height = known[0]
        if dest.exists():
            how = res.made.get(name, "kept")
        elif height is None and build_with_generator(name, lib, dest, generator_dir):
            how = "generator"
        else:
            if height is None and NO_LEAD_RE.search(name):
                height = NO_LEAD_HEIGHT_MM
            mod = footprint_index().get(fp_id)
            extent = fab_extent(mod.read_text(encoding="utf-8")) if mod else None
            if height is not None and extent is not None:
                try:
                    build_box(extent, height, dest)
                    how = f"box {height:g} mm"
                except Exception as exc:                  # no cadquery: keep the board, say so
                    res.warnings.append(f"3D model {name}: could not build a placeholder ({exc})")
                    continue
            else:
                why = "no fabrication outline" if extent is None and height is not None else "height unknown"
                res.warnings.append(f"3D model {name} ({', '.join(refs)}) is not in the KiCad library and was "
                                    f"not made ({why}): give its height in the spec (parts: height_mm, or "
                                    f"mechanical: heights: {{{refs[0] if refs else 'REF'}: mm}})")
                continue
        res.made[name] = how
        new_text = new_text.replace(f'(model "{path}"', f'(model "{PREFIX}/{lib}.3dshapes/{name}.step"')
        if how.startswith("box") and known:
            res.notes.append(f"3D model {name} ({', '.join(refs)}): the library has none; a {known[0]:g} mm "
                             f"envelope box over the fabrication outline stands in ({known[1]})")
        elif how.startswith("box"):
            res.warnings.append(f"3D model {name} ({', '.join(refs)}): the library has none, so a placeholder "
                                f"{how.removeprefix('box ')} high box over the fabrication outline stands in; give "
                                f"height_mm for the real height")
    if new_text != text:
        pcb.write_text(new_text, encoding="utf-8")
    return res
