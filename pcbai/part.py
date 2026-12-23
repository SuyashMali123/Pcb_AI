"""Datasheet PDF -> footprint + 3D model + symbol, with a human check in between.

    draft = draft_part(pdf, name)          # read the datasheet, propose every value
    save_draft(draft, path)                # <name>.part.yaml: review / edit this
    report = build_part(draft, out_dir)    # generate and check all three files

The draft keeps where each value came from (dimension table, drawing callout, the
template package, or the user) and how sure the rules are, so the review can focus on
the uncertain ones. Nothing is generated from a draft the user has not confirmed.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from pcbai.dimextract import Dim, Extracted, detect_body_and_pitch, extract_dimensions, plausible
from pcbai.footprint import DEFAULT_MODEL_PREFIX, FootprintError, generate_footprint, missing_3d_params
from pcbai.packages import DIM_KEYS, PackageError, build_params, choose_template, family_for, match_template, safe_name
from pcbai.pagefind import PACKAGE_RE, PackageHint, page_texts, score_page
from pcbai.pinextract import extract_pin_table, page_score
from pcbai.symbol import Pin, SymbolError, natural_key, normalize_type, SymbolSpec, check_symbol_footprint, check_symbol_node, make_symbol, write_library

LIBRARY = "pcbai"
DRAFT_VERSION = 1


class PartError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- draft

PKG_PIN_RE = re.compile(r"\b(\d{1,3})[- ]?(?:pin|lead|ld|terminal)s?\s+(?:plastic\s+)?([A-Za-z]{2,7})\b", re.I)
# 'TSSOP (PW) | 24', 'TSSOP PW 24', '(TSSOP, 24)', 'TSSOP (24)'
PKG_CODE_RE = re.compile(r"\b([A-Z]{2,7})\s*(?:\(([A-Z]{1,4})\)|([A-Z]{1,4})(?=\s+\d))?\s*[|,(]?\s*(\d{1,3})\b\)?")


def detect_package(pages: list[str], name: str | None = None) -> tuple[str | None, int | None, list[str]]:
    """Most mentioned 'QFN-16' / '16-pin QFN' / 'TSSOP (PW) 24' package in the datasheet.
    A package code that appears in the part name (TCA9535PWR -> PW) gets a strong vote."""
    votes: Counter[tuple[str, int]] = Counter()
    upper_name = (name or "").upper()
    for text in pages:
        for m in PACKAGE_RE.finditer(text.lower()):
            if m.group(2):
                votes[(m.group(1).upper(), int(m.group(2)))] += 1
        for m in PKG_PIN_RE.finditer(text):
            votes[(m.group(2).upper(), int(m.group(1)))] += 1
        for m in PKG_CODE_RE.finditer(text):
            word, code, pins = m.group(1), m.group(2) or m.group(3), int(m.group(4))
            if not _supported(word):
                continue
            votes[(word, pins)] += 1
            if code and len(code) >= 2 and code in upper_name[3:]:
                votes[(word, pins)] += 5
    usable = [(k, n) for k, n in votes.most_common() if _supported(k[0]) and 3 <= k[1] <= 400]
    if not usable:
        return None, None, ["package not recognised in the text"]
    (ptype, pins), n = usable[0]
    others = ", ".join(f"{t}-{p}" for (t, p), _ in usable[1:4])
    return ptype, pins, [f"package {ptype}-{pins} (score {n})" + (f"; also seen: {others}" if others else "")]


def _supported(ptype: str) -> bool:
    try:
        family_for(ptype)
        return True
    except PackageError:
        return False


def _dim_entry(e: Extracted) -> dict[str, Any]:
    return {**e.value.as_dict(), "source": e.source, "evidence": e.text, "confidence": e.confidence}


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(0.03, 0.03 * abs(b))


def _sane(key: str, d: Dim, family: str, size: dict[str, float]) -> bool:
    vals = [v for v in (d.min, d.nom, d.max) if v is not None]
    if not vals or vals != sorted(vals):
        return False
    return all(plausible(key, v, family, size) for v in vals)


def merge_model_dims(ex_dims: dict[str, Extracted], model_dims: dict[str, dict], keys: list[str],
                     given: set[str], family: str = "gullwing") -> list[str]:
    """Combine the rule-based reading with model A's. Agreement raises confidence; the model's value
    replaces template / low-confidence values if it passes the same sanity checks as rule values
    (min <= nom <= max, physical limits for the body size and pitch); a confident rule value that
    disagrees is kept and the model's value noted for the reviewer. Values the user gave are never
    touched."""
    notes = []
    size = {k: ex_dims[k].value.center for k in ("body_size_x", "body_size_y", "pitch") if k in ex_dims}
    for key in keys:
        m = model_dims.get(key)
        if not m or key in given:
            continue
        md = Dim(m.get("min"), m.get("nom"), m.get("max"))
        cur = ex_dims.get(key)
        if not _sane(key, md, family, size):
            notes.append(f"{key}: model A's reading {md.as_dict()} failed the sanity checks, ignored")
            continue
        if cur is not None and _close(cur.value.center, md.center):
            ex_dims[key] = Extracted(cur.value, cur.source, cur.text + " (model agrees)", max(cur.confidence, 0.9))
        elif cur is None or cur.source in ("template", "detected") or cur.confidence < 0.5:
            ex_dims[key] = Extracted(md, "model", "model A reading of the drawing page", 0.6)
        else:
            notes.append(f"{key}: model A reads {md.center:g} mm, kept {cur.value.center:g} from the {cur.source}")
    return notes


def draft_part(pdf: Path, name: str, package: str | None = None, pins: int | None = None,
               body: tuple[float, float] | None = None, pitch: float | None = None,
               exposed_pad: bool | None = None, page: int | None = None, model=None) -> dict[str, Any]:
    """Read a datasheet and propose every value for review. `model` (pcbai.llm.LocalModel), if
    given, reads the drawing page and pin table too; its answers are merged with the rules'."""
    pages = page_texts(pdf)
    if not any(p.strip() for p in pages):
        raise PartError(f"{pdf} has no extractable text (scanned PDF?); enter values by hand")
    notes: list[str] = []
    if not package or not pins:
        dtype, dpins, ev = detect_package(pages, name)
        notes += ev
        package = package or dtype
        pins = pins or dpins
    if not package or not pins:
        raise PartError("could not tell the package and pin count; pass --package and --pins")
    family, quad = family_for(package)

    # which page holds the drawing
    hint = PackageHint(package, pins, body[0] if body else None, body[1] if body else None, pitch)
    if page is None:
        scores = sorted((score_page(t, i, len(pages), hint) for i, t in enumerate(pages)), key=lambda s: -s.score)
        page = scores[0].page
        notes.append(f"package drawing on page {page} (score {scores[0].score:.1f}; next: "
                     + ", ".join(str(s.page) for s in scores[1:3]) + ")")
    text = pages[page - 1] + ("\n" + pages[page] if page < len(pages) else "")

    given = {"body": body is not None, "pitch": pitch is not None}
    if pitch is None:
        _dbody, dpitch, ev = detect_body_and_pitch(text, pins)
        if dpitch:
            pitch = dpitch
            notes += [f"detected {e}" for e in ev if e.startswith("pitch")]

    if exposed_pad is None and family == "no_lead":
        exposed_pad = bool(re.search(r"exposed (?:thermal )?pad|thermal pad|EPAD|powerpad|\bEP\b", "\n".join(pages), re.I))
    has_ep = exposed_pad if family == "no_lead" else None
    hints: dict[str, float] = {}
    if body:
        hints.update(body_size_x=body[0], body_size_y=body[1])
    if pitch:
        hints["pitch"] = pitch
    if body:
        tpl = choose_template(package, pins, body=body, pitch=pitch, has_ep=has_ep)
        ex = extract_dimensions(text, tpl.refs(), family, quad, hints, n_pins=pins)
    else:
        # body unknown: try every known package of this type, keep the one the drawing confirms
        tpl, ex = match_template(text, package, pins, hints, has_ep=has_ep)
        notes.append(f"template {tpl.name} matched the drawing best")
        if "body_size_x" in ex.dims and "body_size_y" in ex.dims:
            body = (ex.dims["body_size_x"].value.center, ex.dims["body_size_y"].value.center)
    for key in ("pitch", "body_size_x", "body_size_y"):
        e = ex.dims.get(key)
        if e is not None and e.source == "hint" and not given["pitch" if key == "pitch" else "body"]:
            ex.dims[key] = Extracted(e.value, "detected", e.text.replace("given", "detected in text"), 0.7)
    if model is not None:
        given_keys = ({"pitch"} if given["pitch"] else set()) | ({"body_size_x", "body_size_y"} if given["body"] else set())
        try:
            mdims = model.dimensions(pages[page - 1], package, pins, DIM_KEYS[family])
            notes += merge_model_dims(ex.dims, mdims, DIM_KEYS[family], given_keys, family)
            notes.append(f"model A read {len(mdims)} dimensions from page {page}")
        except Exception as exc:  # noqa: BLE001 - the rules' reading stands on its own
            notes.append(f"model A failed on the drawing page: {exc}")
    if family == "no_lead" and not exposed_pad:
        ex.dims.pop("EP_size_x", None)
        ex.dims.pop("EP_size_y", None)
    params, pnotes = build_params(tpl, ex.dims, pins, body, quad)
    if family == "no_lead" and not exposed_pad:
        params.pop("EP_size_x", None)
        params.pop("EP_size_y", None)
    notes += pnotes

    table = extract_pin_table(pages, expected_pins=pins, has_ep=bool(exposed_pad and family == "no_lead"))
    notes += [f"pins: {n}" for n in table.notes]
    if model is not None:
        notes += model_pin_table(model, pages, table, name, pins, package)

    dims_review = {k: _dim_entry(v) for k, v in sorted(ex.dims.items())}
    for k in params:
        if k in tpl.refs() and k not in dims_review:
            dims_review[k] = {"nom": tpl.refs()[k], "source": "template", "evidence": tpl.name, "confidence": 0.3}

    return {
        "version": DRAFT_VERSION,
        "name": name,
        "datasheet": str(pdf),
        "package": {"type": package, "pins": pins, "exposed_pad": bool(exposed_pad), "family": family,
                    "body": list(body) if body else None, "pitch": pitch, "page": page,
                    "template": tpl.name},
        "footprint": {"family": family, "params": params},
        "review": {"dimensions": dims_review, "pin_table_page": table.page},
        "symbol": {"reference": "U", "description": "", "keywords": ""},
        "pins": [{"pin": p.number, "name": p.name, "type": p.type,
                  **({"guessed": True} if p.inferred_type else {})} for p in table.pins],
        "notes": notes,
        "confirmed": False,
    }


def model_pin_table(model, pages: list[str], table, name: str, pins: int, package: str) -> list[str]:
    """Ask model A for the pin table; use it where the rules found fewer pins than the package has."""
    found = sum(1 for p in table.pins if p.number.isdigit() and 1 <= int(p.number) <= pins)
    if found >= pins:
        return []
    i = (table.page - 1) if table.page else max(range(len(pages)), key=lambda k: page_score(pages[k]))
    text = pages[i] + ("\n" + pages[i + 1] if i + 1 < len(pages) else "")
    try:
        got = model.pin_table(text, name, pins, package)
    except Exception as exc:  # noqa: BLE001
        return [f"pins: model A failed: {exc}"]
    numbered = [(n, nm) for n, nm in got if n.isdigit() and 1 <= int(n) <= pins]
    if len(numbered) <= found:
        return [f"pins: model A found {len(numbered)} pins, kept the rules' {found}"]
    have = {p.number for p in table.pins}
    extra = [Pin(n, nm, normalize_type(None, nm)[0], inferred_type=True) for n, nm in numbered if n not in have]
    table.pins = sorted(table.pins + extra, key=lambda p: natural_key(p.number))
    return [f"pins: {len(extra)} pins added from model A (page {i + 1}); check their names and types"]


def save_draft(draft: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ("# pcb-ai part draft. Check every value against the datasheet, edit what is wrong,\n"
              "# set 'confirmed: true', then run: python -m pcbai part --from " + path.name + "\n"
              "# footprint.params are what the generator uses; review.dimensions shows where each\n"
              "# number came from (table / drawing / hint / template) and how sure the rules are.\n")
    path.write_text(header + yaml.safe_dump(draft, sort_keys=False, allow_unicode=True, width=110), encoding="utf-8")


def load_draft(path: Path) -> dict:
    draft = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(draft, dict) or draft.get("version") != DRAFT_VERSION:
        raise PartError(f"{path} is not a pcb-ai part draft (version {DRAFT_VERSION})")
    return draft


def review_text(draft: dict) -> str:
    """Human-readable summary for the confirmation prompt."""
    pk = draft["package"]
    lines = [f"Part {draft['name']}: {pk['type']}-{pk['pins']}"
             + (" + exposed pad" if pk.get("exposed_pad") else "")
             + (f", body {pk['body'][0]} x {pk['body'][1]} mm" if pk.get("body") else "")
             + (f", pitch {pk['pitch']} mm" if pk.get("pitch") else "")
             + f"  (drawing page {pk.get('page')}, template {pk.get('template')})", "",
             f"  {'dimension':16} {'min':>7} {'nom':>7} {'max':>7}  source    conf  evidence"]
    for key, d in draft["review"]["dimensions"].items():
        def f(v):
            return f"{v:7.3f}" if isinstance(v, (int, float)) else "      -"
        flag = "  <-- check" if d.get("confidence", 0) < 0.5 else ""
        lines.append(f"  {key:16} {f(d.get('min'))} {f(d.get('nom'))} {f(d.get('max'))}  {d['source']:<8} "
                     f"{d.get('confidence', 0):4.2f}  {str(d.get('evidence'))[:38]}{flag}")
    lines += ["", f"  pins ({len(draft['pins'])}, table on page {draft['review'].get('pin_table_page')}):"]
    row = []
    for p in draft["pins"]:
        row.append(f"{p['pin']}:{p['name']}({p['type']}{'?' if p.get('guessed') else ''})")
    for i in range(0, len(row), 6):
        lines.append("    " + "  ".join(row[i:i + 6]))
    if draft.get("notes"):
        lines += ["", "  notes:"] + [f"    - {n}" for n in draft["notes"]]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- build

@dataclass
class PartReport:
    footprints: list[Path] = field(default_factory=list)
    models: list[Path] = field(default_factory=list)
    symbol_lib: Path | None = None
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def _rename_footprint(path: Path, new_name: str) -> Path:
    text = path.read_text(encoding="utf-8")
    old = path.stem
    text = text.replace(f'(footprint "{old}"', f'(footprint "{new_name}"', 1)
    new_path = path.with_name(new_name + ".kicad_mod")
    new_path.write_text(text, encoding="utf-8")
    path.unlink()
    return new_path


def build_part(draft: dict, out_dir: Path, model_prefix: str = DEFAULT_MODEL_PREFIX,
               run_kicad_checks: bool = True) -> PartReport:
    """Generate footprint, 3D model and symbol from a confirmed draft, and check them."""
    import tempfile

    from pcbai.kicad import check_footprint_library, check_symbol_library, kicad_cli_command
    from pcbai.model3d import check_model

    rep = PartReport()
    name = safe_name(draft["name"])
    fam = draft["footprint"]["family"]
    params = draft["footprint"]["params"]
    model = not missing_3d_params(fam, params)
    if not model:
        rep.warnings.append("no 3D model: missing " + "; ".join(missing_3d_params(fam, params)))
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. footprint (+ STEP) into a scratch folder, then into the library
    with tempfile.TemporaryDirectory(prefix="pcbai_part_") as tmp:
        ds = draft.get("datasheet_url") or Path(draft["datasheet"]).name
        try:
            res = generate_footprint(fam, params, Path(tmp), datasheet=ds,
                                     model=model, model_prefix=model_prefix, library=LIBRARY)
        except FootprintError as exc:
            if not model:
                rep.problems.append(f"footprint: {exc}")
                return rep
            # the 3D script is stricter than the footprint generator: keep the footprint
            rep.warnings.append("3D model failed (check heights and lead dimensions); footprint built without it: "
                                + str(exc).splitlines()[-1][:120])
            try:
                res = generate_footprint(fam, params, Path(tmp), datasheet=ds, model=False, library=LIBRARY)
            except FootprintError as exc2:
                rep.problems.append(f"footprint: {exc2}")
                return rep
        rep.warnings += res.warnings
        for src in res.files + res.models:
            dest = out_dir / src.relative_to(tmp)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and dest.read_bytes() != src.read_bytes() and src.suffix == ".kicad_mod":
                # same package name, different numbers: keep both
                src = _rename_footprint(src, f"{name}_{src.stem}")
                dest = dest.with_name(src.name)
                rep.warnings.append(f"a different {src.stem.split('_', 1)[1]} already exists; saved as {src.stem}")
            dest.write_bytes(src.read_bytes())
            (rep.models if dest.suffix == ".step" else rep.footprints).append(dest)

    main_fp = min(rep.footprints, key=lambda p: len(p.stem))  # without _ThermalVias
    for fp in rep.footprints:
        if rep.models:
            step = max((m for m in rep.models if fp.stem.endswith(m.stem) or fp.stem.startswith(m.stem)
                        or m.stem in fp.stem), key=lambda m: len(m.stem), default=rep.models[0])
            chk = check_model(step, fp)
            rep.checks.append(f"3D {step.name} vs {fp.name}: {'OK' if chk.ok else 'FAILED'}")
            rep.problems += [f"3D: {p}" for p in chk.problems]

    # 2. symbol, cross-checked with the footprint's pads
    pins = [Pin(str(p["pin"]), str(p["name"]), str(p.get("type") or "unspecified"),
                side=p.get("side"), hidden=bool(p.get("hidden"))) for p in draft["pins"]]
    sym = draft.get("symbol") or {}
    spec = SymbolSpec(name=name, pins=pins, reference=sym.get("reference", "U"), value=draft["name"],
                      footprint=f"{LIBRARY}:{main_fp.stem}", datasheet=draft.get("datasheet_url", ""),
                      description=sym.get("description", ""), keywords=sym.get("keywords", ""),
                      fp_filters=main_fp.stem + "*")
    try:
        node, _layout, warnings = make_symbol(spec)
    except SymbolError as exc:
        rep.problems.append(f"symbol: {exc}")
        return rep
    rep.warnings += [w for w in warnings if "guessed" not in w]
    sym_problems = check_symbol_node(node) + check_symbol_footprint(pins, main_fp)
    rep.problems += [f"symbol: {p}" for p in sym_problems]
    if not sym_problems:
        rep.symbol_lib = out_dir / f"{LIBRARY}.kicad_sym"
        write_library(rep.symbol_lib, [node])

    # 3. KiCad loads everything
    if run_kicad_checks and kicad_cli_command() is not None:
        ok, log = check_footprint_library(main_fp.parent)
        rep.checks.append(f"kicad-cli footprints: {'OK' if ok else 'FAILED'} ({log.splitlines()[0]})")
        if not ok:
            rep.problems.append("KiCad could not load the footprint library")
        if rep.symbol_lib:
            ok, log, _svgs = check_symbol_library(rep.symbol_lib)
            rep.checks.append(f"kicad-cli symbols: {'OK' if ok else 'FAILED'} ({log.splitlines()[0]})")
            if not ok:
                rep.problems.append("KiCad could not load the symbol library")
    elif run_kicad_checks:
        rep.warnings.append("KiCad not found: skipped the kicad-cli load checks")
    return rep
