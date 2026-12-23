"""Known packages as templates for new parts.

The dataset (data/processed/footprint_params.jsonl, built from KiCad's footprint
generator data) holds ~1,100 reviewed parameter sets. For a new part we take the most
similar one (same package type and pin count, nearest body size and pitch) as a
template: it supplies the style settings KiCad's librarians chose (pad shape, paste
split, thermal vias, IPC class, library) and reference values that help assign the
numbers read from the datasheet. The datasheet numbers then replace the template's.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from pcbai.dimextract import Dim, Extracted

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET = REPO_ROOT / "data" / "processed" / "footprint_params.jsonl"

GULLWING_DUAL = ("SOIC", "SO", "SOP", "SSOP", "TSSOP", "HTSSOP", "MSOP", "HMSOP", "VSSOP", "QSOP",
                 "TSOP", "TSOP-I", "TSOP-II", "SOT", "TSOT", "SC-70", "SC-74", "SOJ", "LSSOP", "WSSOP", "HSOP")
GULLWING_QUAD = ("QFP", "LQFP", "TQFP", "PQFP", "VQFP", "MQFP", "HTQFP", "HLQFP", "WQFP")
NO_LEAD_DUAL = ("DFN", "TDFN", "UDFN", "WDFN", "XDFN", "VDFN", "SON", "WSON", "VSON", "USON", "XSON",
                "TSON", "HVSON", "X2SON")
NO_LEAD_QUAD = ("QFN", "VQFN", "WQFN", "UQFN", "TQFN", "HVQFN", "XQFN", "LFCSP", "MLF", "MLP", "LGA",
                "VFQFPN", "UFQFPN")

DIM_KEYS = {
    "gullwing": ["pitch", "body_size_x", "body_size_y", "overall_size_x", "overall_size_y",
                 "overall_height", "body_height", "body_pcb_gap", "lead_width", "lead_len", "lead_height"],
    "no_lead": ["pitch", "body_size_x", "body_size_y", "overall_height", "body_pcb_gap",
                "lead_width", "lead_len", "lead_height", "EP_size_x", "EP_size_y"],
}
# style settings carried over from the template; everything else is dropped
STYLE_KEYS = ("device_type", "ipc_class", "library", "library_Suffix", "lead_shape", "heel_reduction",
              "EP_num_paste_pads", "thermal_vias", "EP_chamfer", "chamfer_edge_pins", "EP_paste_coverage",
              "force_small_pitch_ipc_definition", "ipc_density", "marker")
# templates using these are special cases; avoid them when anything else fits
EXOTIC_KEYS = ("pad_overrides", "deleted_pins", "hidden_pins", "pad_numbers", "custom_name_format",
               "EP_size_x_overwrite", "pad_width", "pad_center_to_center_x", "lead_width_min",
               "lead_center_pos_x", "EP_center_x", "EP_center_y", "rule_areas", "use_name_format",
               "pad_to_pad_min_x_overwrite", "pad_size_y_overwrite", "lead_len_V", "top_slug")


class PackageError(ValueError):
    pass


def family_for(device_type: str) -> tuple[str, bool]:
    """(generator family, is_quad) for a package type such as 'TSSOP' or 'VQFN'."""
    t = device_type.upper().strip()
    for fam, dual, quad in (("gullwing", GULLWING_DUAL, GULLWING_QUAD), ("no_lead", NO_LEAD_DUAL, NO_LEAD_QUAD)):
        if t in quad:
            return fam, True
        if t in dual:
            return fam, False
    # prefix match: 'HTSSOP-EP' -> TSSOP family, 'VQFN-HR' -> QFN family
    for fam, dual, quad in (("no_lead", NO_LEAD_DUAL, NO_LEAD_QUAD), ("gullwing", GULLWING_DUAL, GULLWING_QUAD)):
        for name in sorted(quad + dual, key=len, reverse=True):
            if name in t:
                return fam, name in quad
    raise PackageError(f"package type {device_type!r} not supported yet (gull-wing and no-lead packages are)")


@lru_cache(maxsize=1)
def load_dataset(path: str = str(DATASET)) -> tuple[dict, ...]:
    p = Path(path)
    if not p.exists():
        raise PackageError(f"{p} not found: run python -m data_pipeline.collect_footprint_params")
    return tuple(json.loads(line) for line in p.open(encoding="utf-8"))


def signal_pins(record: dict) -> int:
    return 2 * ((record.get("num_pins_x") or 0) + (record.get("num_pins_y") or 0))


def nominal(record: dict, key: str) -> float | None:
    d = record.get("dimensions_mm", {}).get(key)
    if not d:
        return None
    if d.get("nom") is not None:
        return d["nom"]
    vals = [v for v in (d.get("min"), d.get("max")) if v is not None]
    return sum(vals) / len(vals) if vals else None


@dataclass
class Template:
    record: dict
    score: float

    @property
    def name(self) -> str:
        return self.record["name"]

    @property
    def family(self) -> str:
        return self.record["family"]

    def refs(self) -> dict[str, float]:
        out = {}
        for key in DIM_KEYS[self.family]:
            v = nominal(self.record, key)
            if v is not None:
                out[key] = v
        return out


def choose_template(device_type: str, pins: int, body: tuple[float, float] | None = None,
                    pitch: float | None = None, has_ep: bool | None = None,
                    exclude: set[str] | frozenset[str] = frozenset(), dataset=None) -> Template:
    family, quad = family_for(device_type)
    want_t = device_type.upper()
    best: Template | None = None
    for r in dataset or load_dataset():
        if r["family"] != family or r["id"] in exclude or r["name"] in exclude:
            continue
        rt = (r.get("device_type") or "").upper()
        try:
            r_quad = family_for(rt)[1] if rt else bool(r.get("num_pins_x"))
        except PackageError:
            continue
        if r_quad != quad and pins > 4:
            continue
        score = 0.0
        score += 3.0 if rt == want_t else (1.0 if rt and (rt in want_t or want_t in rt) else 0.0)
        n = signal_pins(r)
        score += 3.0 if n == pins else -abs(n - pins) / max(pins, 1) * 2
        if pitch:
            p = nominal(r, "pitch")
            score += 2.5 if p and abs(p - pitch) < 1e-3 else -2.0
        if body:
            bx, by = nominal(r, "body_size_x"), nominal(r, "body_size_y")
            if bx and by:
                score -= (abs(bx - body[0]) + abs(by - body[1])) * 1.5
        if has_ep is not None:
            score += 1.0 if ("EP_size_x" in r["params"]) == has_ep else -2.0
        score -= 2.0 * sum(1 for k in EXOTIC_KEYS if k in r["params"])
        score -= 0.5 * len(r.get("dimension_errors") or [])
        if best is None or score > best.score:
            best = Template(r, score)
    if best is None:
        raise PackageError(f"no known {family} package to use as a template")
    return best


def dim_to_generator(d: Dim) -> Any:
    out: dict[str, float] = {}
    if d.min is not None:
        out["minimum"] = d.min
    if d.nom is not None:
        out["nominal"] = d.nom
    if d.max is not None:
        out["maximum"] = d.max
    if d.min is not None and d.max is not None and d.min == d.max:
        return d.min
    if list(out) == ["nominal"]:
        return out["nominal"]
    return out


def split_pins(template: Template, pins: int, body: tuple[float, float] | None, quad: bool) -> tuple[int, int]:
    tx, ty = template.record.get("num_pins_x") or 0, template.record.get("num_pins_y") or 0
    if signal_pins(template.record) == pins:
        return tx, ty
    if not quad:
        if pins % 2:
            raise PackageError(f"a dual-row package needs an even pin count, got {pins}")
        return (0, pins // 2) if tx == 0 else (pins // 2, 0)
    if pins % 4 == 0 and (not body or abs(body[0] - body[1]) < 0.05):
        return pins // 4, pins // 4
    bx, by = body if body else (1.0, 1.0)
    nx = round(pins / 2 * bx / (bx + by))
    return nx, pins // 2 - nx


def build_params(template: Template, dims: dict[str, Extracted], pins: int,
                 body: tuple[float, float] | None, quad: bool) -> tuple[dict, list[str]]:
    """Generator parameters: template style + datasheet numbers. Returns (params, notes)."""
    family = template.family
    src = template.record["params"]
    params: dict[str, Any] = {k: src[k] for k in STYLE_KEYS if k in src}
    notes: list[str] = []
    for key in DIM_KEYS[family]:
        if key in dims:
            params[key] = dim_to_generator(dims[key].value)
        elif key in src:
            params[key] = src[key]
            notes.append(f"{key}: taken from template {template.name} (not found in the datasheet)")
    nx, ny = split_pins(template, pins, body, quad)
    params["num_pins_x"], params["num_pins_y"] = nx, ny

    # gull-wing heights: the generator rejects three inconsistent maxima
    hk = [k for k in ("body_height", "body_pcb_gap", "overall_height") if k in params]
    if family == "gullwing" and len(hk) == 3:
        def mx(k):
            d = dims[k].value if k in dims else None
            if d is not None:
                return d.max if d.max is not None else d.center
            return nominal(template.record, k) if k not in src or not isinstance(src[k], (int, float)) else src[k]
        try:
            if abs(mx("body_height") + mx("body_pcb_gap") - mx("overall_height")) > 0.01:
                params.pop("body_height")
                notes.append("body_height dropped: it disagrees with overall_height - body_pcb_gap")
        except TypeError:
            params.pop("body_height")

    # exposed pad style settings only make sense for a similar pad
    if family == "no_lead":
        if "EP_size_x" not in params:
            for k in ("EP_num_paste_pads", "thermal_vias", "EP_chamfer", "EP_paste_coverage"):
                params.pop(k, None)
        elif "thermal_vias" in params:
            tx = nominal(template.record, "EP_size_x")
            new = dims["EP_size_x"].value.center if "EP_size_x" in dims else tx
            if not tx or abs(new - tx) / tx > 0.25:
                params.pop("thermal_vias")
                notes.append("thermal vias dropped: exposed pad differs from the template's")
    return params, notes


PART_NAME_RE = re.compile(r"[^A-Za-z0-9_.+-]+")


def safe_name(text: str) -> str:
    return PART_NAME_RE.sub("_", text).strip("_") or "PART"


def candidate_templates(device_type: str, pins: int, has_ep: bool | None = None, k: int = 15,
                        exclude: set[str] | frozenset[str] = frozenset(), dataset=None) -> list[Template]:
    """Distinct known packages of this type and pin count (one per body/pitch combination)."""
    family, quad = family_for(device_type)
    seen: set[tuple] = set()
    out: list[Template] = []
    pool = [r for r in (dataset or load_dataset()) if r["family"] == family and r["id"] not in exclude]
    want = device_type.upper()

    def rank(r: dict) -> float:
        rt = (r.get("device_type") or "").upper()
        score = 3.0 if rt == want else (1.0 if rt and (rt in want or want in rt) else 0.0)
        score += 3.0 if signal_pins(r) == pins else -abs(signal_pins(r) - pins) / max(pins, 1) * 3
        if has_ep is not None and family == "no_lead":
            score += 1.0 if ("EP_size_x" in r["params"]) == has_ep else -2.0
        score -= 2.0 * sum(1 for key in EXOTIC_KEYS if key in r["params"])
        return score

    for r in sorted(pool, key=rank, reverse=True):
        try:
            if r.get("device_type") and family_for(r["device_type"])[1] != quad and pins > 4:
                continue
        except PackageError:
            continue
        sig = (nominal(r, "body_size_x"), nominal(r, "body_size_y"), nominal(r, "pitch"))
        if None in sig or sig in seen:
            continue
        seen.add(sig)
        out.append(Template(r, rank(r)))
        if len(out) >= k:
            break
    return out


MATCH_WEIGHTS = {"body_size_x": 3.0, "body_size_y": 3.0, "pitch": 3.0, "overall_size_x": 2.0,
                 "overall_size_y": 1.0, "lead_width": 1.0, "EP_size_x": 1.0, "EP_size_y": 1.0,
                 "lead_len": 0.5, "overall_height": 0.5}


def match_template(text: str, device_type: str, pins: int, hints: dict[str, float] | None = None,
                   has_ep: bool | None = None, exclude: set[str] | frozenset[str] = frozenset(),
                   dataset=None):
    """Try known packages of this type as templates and keep the one whose numbers the
    drawing confirms best. Returns (template, extraction)."""
    from pcbai.dimextract import extract_dimensions

    family, quad = family_for(device_type)
    hints = hints or {}
    best = None
    for tpl in candidate_templates(device_type, pins, has_ep, exclude=exclude, dataset=dataset):
        ex = extract_dimensions(text, tpl.refs(), family, quad, hints, n_pins=pins)
        score = 0.0
        for key, w in MATCH_WEIGHTS.items():
            if key not in tpl.refs():
                continue
            got = ex.dims.get(key)
            if got is None:
                score -= 0.3 * w
            elif got.source in ("table", "drawing"):
                score += w * got.confidence
            elif got.source == "hint":
                score += 0.2 * w
        score += 0.05 * tpl.score  # tie-break: closer type / pin count
        if best is None or score > best[0]:
            best = (score, tpl, ex)
    if best is None:
        raise PackageError(f"no known {device_type} package with about {pins} pins")
    return best[1], best[2]
