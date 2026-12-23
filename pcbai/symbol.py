"""Pin table -> KiCad schematic symbol (.kicad_sym), following KiCad Library Conventions.

Layout rules (as in KiCad's own IC symbols):
  * 100 mil (2.54 mm) grid; pin ends on the grid; pin length 100 mil (150 mil when pin
    numbers have 3+ characters, e.g. BGA "A10").
  * Supply inputs on top, ground on the bottom, inputs left, outputs right; the rest
    (I/O, passive) is balanced between left and right, keeping groups such as PA0..PA15
    together, with a blank row between groups.
  * Pins with the same name (GND on pins 5, 10 and the exposed pad) are stacked: one
    visible pin, the others invisible and passive, so no hidden power pin creates an
    implicit global net (KLC S4.3).
  * Body is a filled rectangle; Reference and Value above it; Footprint, Datasheet,
    Description, keywords and footprint filters as hidden fields.

Output is the KiCad 9 symbol library format (version 20241209), which KiCad 9 and 10
open; KiCad 8 cannot.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from pcbai.sexpr import Sym, dumps, find_all, loads, walk

SYMBOL_LIB_VERSION = 20241209  # KiCad 9
GRID = 2.54
FONT = 1.27
NAME_OFFSET = 1.016
CHAR_W = 1.1  # generous average width of a 1.27 mm KiCad stroke-font character

PIN_TYPES = {
    "input", "output", "bidirectional", "tri_state", "passive", "free", "unspecified",
    "power_in", "power_out", "open_collector", "open_emitter", "no_connect",
}
# Spellings found in datasheet pin tables and in hand-written tables.
TYPE_ALIASES = {
    "i": "input", "in": "input", "di": "input", "ai": "input", "analog in": "input",
    "o": "output", "out": "output", "do": "output", "ao": "output", "analog out": "output",
    "io": "bidirectional", "i/o": "bidirectional", "bidir": "bidirectional", "inout": "bidirectional",
    "b": "bidirectional", "dio": "bidirectional",
    "z": "tri_state", "tristate": "tri_state", "tri-state": "tri_state", "3s": "tri_state",
    "p": "power_in", "pwr": "power_in", "power": "power_in", "s": "power_in", "supply": "power_in",
    "g": "power_in", "gnd": "power_in", "ground": "power_in", "power input": "power_in",
    "po": "power_out", "power output": "power_out",
    "od": "open_collector", "open_drain": "open_collector", "open drain": "open_collector",
    "oc": "open_collector", "open collector": "open_collector",
    "oe": "open_emitter", "open source": "open_emitter", "open_source": "open_emitter",
    "nc": "no_connect", "dnc": "no_connect", "n/c": "no_connect", "not connected": "no_connect",
    "a": "passive", "analog": "passive", "pass": "passive", "-": "passive",
}

GROUND_RE = re.compile(r"^(?:[ADPS]?GND\w*|[ADP]?VSS\w*|VEE\w*|V-|EP|EPAD|PAD|THERMAL\w*|PGND\d*)$", re.I)
SUPPLY_RE = re.compile(r"^(?:[ADP]?V(?:CC|DD|IN|BAT|BUS|IO|DDIO|S|M|\+)\w*|V\+|VCAP\w*)$", re.I)
NC_RE = re.compile(r"^(?:NC|N\.C\.|DNC|N/C|RSVD|RESERVED)\d*$", re.I)
GPIO_RE = re.compile(r"^(?:P[A-Z]\d+|GPIO_?\d+|IO_?\d+|P\d+[._]\d+|D\d+)\b", re.I)
OUTPUT_RE = re.compile(r"^(?:VOUT|VO|SW|LX|OUT\w*|TX\w*|DO\w*|MISO|PG|PGOOD|INT\w*|IRQ\w*)$", re.I)
INPUT_RE = re.compile(r"^(?:EN|EN\w*|CE|N?RST|RESET\w*|N?RESET|IN\w*|RX\w*|DI\w*|MOSI|SCK|SCLK|SCL|CS\w*|N?CS|FB|SS|BOOT\w*)$", re.I)


class SymbolError(ValueError):
    """The pin table cannot make a valid symbol."""


@dataclass
class Pin:
    number: str
    name: str
    type: str = "unspecified"
    side: str | None = None  # left/right/top/bottom; None = automatic
    hidden: bool = False
    inferred_type: bool = False  # type guessed from the name, should be confirmed


@dataclass
class SymbolSpec:
    name: str
    pins: list[Pin]
    reference: str = "U"
    value: str | None = None
    footprint: str = ""
    datasheet: str = ""
    description: str = ""
    keywords: str = ""
    fp_filters: str = ""


@dataclass
class PlacedPin:
    pin: Pin
    x: float
    y: float
    rot: int  # 0 = pointing right (left side), 180 left, 90 up (bottom), 270 down (top)
    length: float
    hidden: bool
    type: str


@dataclass
class Layout:
    pins: list[PlacedPin]
    body: tuple[float, float, float, float]  # x0, y0 (top), x1, y1 (bottom); y up
    warnings: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------------- input

def normalize_type(raw: str | None, name: str) -> tuple[str, bool]:
    """Map a datasheet/table type to a KiCad pin type; infer from the name if empty.

    Returns (type, inferred)."""
    t = (raw or "").strip().lower().replace("_", " ").strip()
    if t:
        key = t.replace(" ", "_")
        if key in PIN_TYPES:
            return key, False
        if t in TYPE_ALIASES:
            return TYPE_ALIASES[t], False
        if t.replace(" ", "") in TYPE_ALIASES:
            return TYPE_ALIASES[t.replace(" ", "")], False
        raise SymbolError(f"unknown pin type {raw!r} for pin {name!r}; use one of {sorted(PIN_TYPES)}")
    n = name.strip()
    if NC_RE.match(n):
        return "no_connect", True
    if GROUND_RE.match(n) or SUPPLY_RE.match(n):
        return "power_in", True
    if GPIO_RE.match(n):
        return "bidirectional", True
    if n.upper() in ("VOUT", "VO"):
        return "power_out", True
    if OUTPUT_RE.match(n):
        return "output", True
    if INPUT_RE.match(n):
        return "input", True
    return "unspecified", True


def natural_key(text: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def _row_get(row: dict[str, Any], *names: str) -> Any:
    for n in names:
        for k, v in row.items():
            if k and k.strip().lower() == n:
                return v
    return None


def pins_from_rows(rows: Iterable[dict[str, Any]]) -> list[Pin]:
    """Build pins from dict rows with keys number/pin, name, type (optional), side
    (optional), hidden (optional). Several pin numbers may share a row: "5, 10, 33"."""
    pins: list[Pin] = []
    for i, row in enumerate(rows, 1):
        number = _row_get(row, "number", "pin", "pin_number", "no", "#")
        name = _row_get(row, "name", "pin_name", "signal", "function")
        if number in (None, "") or name in (None, ""):
            raise SymbolError(f"row {i}: needs a pin number and a name, got {row}")
        ptype, inferred = normalize_type(_row_get(row, "type", "electrical_type", "io", "i/o"), str(name))
        side = _row_get(row, "side")
        side = str(side).strip().lower() if side not in (None, "") else None
        if side and side not in ("left", "right", "top", "bottom"):
            raise SymbolError(f"row {i}: side must be left/right/top/bottom, got {side!r}")
        hidden = str(_row_get(row, "hidden") or "").strip().lower() in ("1", "yes", "true", "y")
        for num in re.split(r"[,\s;]+", str(number).strip()):
            if num:
                pins.append(Pin(num, str(name).strip(), ptype, side, hidden, inferred))
    return pins


def load_pin_table(path: Path) -> list[Pin]:
    """Read a pin table from .csv/.tsv, .json (list of objects) or .yaml."""
    text = path.read_text(encoding="utf-8-sig")
    suffix = path.suffix.lower()
    if suffix in (".json",):
        data = json.loads(text)
        rows = data["pins"] if isinstance(data, dict) else data
    elif suffix in (".yaml", ".yml"):
        import yaml
        data = yaml.safe_load(text)
        rows = data["pins"] if isinstance(data, dict) else data
    else:
        dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=",;\t")
        rows = list(csv.DictReader(io.StringIO(text), dialect=dialect))
    return pins_from_rows(rows)


def validate_pins(pins: list[Pin]) -> list[str]:
    """Raise on errors; return warnings."""
    if not pins:
        raise SymbolError("pin table is empty")
    seen: dict[str, str] = {}
    for p in pins:
        if p.number in seen:
            raise SymbolError(f"pin number {p.number!r} appears twice ({seen[p.number]!r} and {p.name!r})")
        seen[p.number] = p.name
        if p.type not in PIN_TYPES:
            raise SymbolError(f"pin {p.number}: invalid type {p.type!r}")
    warnings = [f"pin {p.number} {p.name}: type '{p.type}' guessed from the name, please confirm"
                for p in pins if p.inferred_type]
    return warnings


# ---------------------------------------------------------------------------- layout

def _group_key(name: str) -> str:
    """PA0 -> 'PA', GPIO12 -> 'GPIO', SDA -> 'SDA'."""
    m = re.match(r"^([A-Za-z_]+?)_?\d", name)
    return (m.group(1) if m else name).upper()


def _default_side(p: Pin) -> str | None:
    if p.side:
        return p.side
    if p.type == "power_in":
        return "bottom" if GROUND_RE.match(p.name) else "top"
    if p.type == "input":
        return "left"
    if p.type in ("output", "power_out", "open_collector", "open_emitter", "tri_state"):
        return "right"
    return None  # bidirectional / passive / unspecified / free / no_connect: balance


# Which pin of a stack stays visible (and keeps its type).
TYPE_PRIORITY = ["power_in", "power_out", "output", "bidirectional", "tri_state", "input",
                 "open_collector", "open_emitter", "passive", "unspecified", "free", "no_connect"]


def _slots(pins: list[Pin]) -> list[list[Pin]]:
    """Stack pins that share a name (no-connect pins are never stacked). The first
    pin of a slot is the visible one: most significant type, then lowest number."""
    by_key: dict[str, list[Pin]] = {}
    order: list[str] = []
    for p in pins:
        k = f"\0NC{p.number}" if p.type == "no_connect" else p.name
        if k not in by_key:
            by_key[k] = []
            order.append(k)
        by_key[k].append(p)
    return [sorted(by_key[k], key=lambda q: (TYPE_PRIORITY.index(q.type), natural_key(q.number)))
            for k in order]


def _rows_with_gaps(slots: list[list[Pin]]) -> list[list[Pin] | None]:
    """Sort slots into groups (PA*, PB*, single function pins) with a gap between
    multi-pin groups."""
    groups: dict[str, list[list[Pin]]] = {}
    for s in slots:
        groups.setdefault(_group_key(s[0].name), []).append(s)
    for g in groups.values():
        g.sort(key=lambda s: natural_key(s[0].name))
    singles = [g[0] for k, g in groups.items() if len(g) == 1]
    multis = [g for k, g in sorted(groups.items(), key=lambda kv: natural_key(kv[0])) if len(g) > 1]
    rows: list[list[Pin] | None] = []
    # single-pin functions keep table order (usually meaningful: EN, FB, ...)
    single_ids = {id(s) for s in singles}
    rows.extend(s for s in slots if id(s) in single_ids)
    for g in multis:
        if rows:
            rows.append(None)
        rows.extend(g)
    return rows


def _text_w(name: str) -> float:
    if name in ("~", ""):
        return 0.0
    return len(re.sub(r"[~{}]", "", name)) * CHAR_W


def layout_symbol(pins: list[Pin]) -> Layout:
    warnings: list[str] = []
    sides: dict[str, list[list[Pin]]] = {"left": [], "right": [], "top": [], "bottom": []}
    flexible: list[list[Pin]] = []
    for slot in _slots(pins):
        explicit = next((p.side for p in slot if p.side), None)
        s = explicit or _default_side(slot[0])
        (sides[s] if s else flexible).append(slot)

    # balance flexible slots by group, largest groups first, onto the shorter side
    flex_groups: dict[str, list[list[Pin]]] = {}
    for slot in flexible:
        key = "~NC" if slot[0].type == "no_connect" else _group_key(slot[0].name)
        flex_groups.setdefault(key, []).append(slot)
    for key, grp in sorted(flex_groups.items(), key=lambda kv: (kv[0] == "~NC", -len(kv[1]), natural_key(kv[0]))):
        target = "left" if len(sides["left"]) <= len(sides["right"]) else "right"
        sides[target].extend(grp)

    rows = {s: _rows_with_gaps(sides[s]) for s in ("left", "right")}
    tops, bottoms = sides["top"], sides["bottom"]
    tops.sort(key=lambda s: natural_key(s[0].name))
    bottoms.sort(key=lambda s: natural_key(s[0].name))

    max_num = max(len(p.number) for p in pins)
    plen = GRID if max_num <= 2 else 1.5 * GRID

    def name_w(slots: Iterable[list[Pin] | None]) -> float:
        return max([_text_w(s[0].name) for s in slots if s] or [0.0])

    left_w, right_w = name_w(rows["left"]), name_w(rows["right"])
    top_h, bot_h = name_w(tops), name_w(bottoms)

    # width: room for left and right names facing each other, and for top/bottom pins
    need_w = max(left_w + right_w + 2 * NAME_OFFSET + GRID,
                 (max(len(tops), len(bottoms)) + 1) * GRID,
                 4 * GRID)
    pin_x = math.ceil((need_w / 2 + plen) / GRID) * GRID
    hw = pin_x - plen

    n_rows = max(len(rows["left"]), len(rows["right"]), 1)
    # vertical room: side pins start one grid below the top edge, or below top names
    mt = max(GRID, math.ceil((top_h + NAME_OFFSET + 0.5) / GRID) * GRID) if tops else GRID
    mb = max(GRID, math.ceil((bot_h + NAME_OFFSET + 0.5) / GRID) * GRID) if bottoms else GRID
    y_first = 0.0
    y_last = -(n_rows - 1) * GRID
    top_end = math.ceil((y_first + mt + plen) / GRID - 1e-9) * GRID
    bot_end = math.floor((y_last - mb - plen) / GRID + 1e-9) * GRID
    body_top, body_bot = top_end - plen, bot_end + plen
    # side pins must clear the top/bottom names
    if tops and y_first > body_top - top_h - NAME_OFFSET:
        warnings.append("top pin names may overlap side pins")

    shift = round(((body_top + body_bot) / 2) / GRID) * GRID

    placed: list[PlacedPin] = []

    def place(slot: list[Pin], x: float, y: float, rot: int) -> None:
        for i, p in enumerate(slot):
            stacked_hidden = i > 0
            ptype = "passive" if stacked_hidden else p.type
            placed.append(PlacedPin(p, round(x, 4), round(y - shift, 4), rot, plen,
                                    hidden=p.hidden or stacked_hidden, type=ptype))

    for side, x, rot in (("left", -pin_x, 0), ("right", pin_x, 180)):
        for i, slot in enumerate(rows[side]):
            if slot:
                place(slot, x, y_first - i * GRID, rot)
    for slots_, y, rot in ((tops, top_end, 270), (bottoms, bot_end, 90)):
        n = len(slots_)
        for i, slot in enumerate(slots_):
            place(slot, (i - (n - 1) // 2) * GRID, y, rot)

    body = (-hw, body_top - shift, hw, body_bot - shift)
    return Layout(placed, body, warnings)


# ---------------------------------------------------------------------------- output

def _effects(justify: str | None = None, hide: bool = False) -> list:
    e: list = [Sym("effects"), [Sym("font"), [Sym("size"), FONT, FONT]]]
    if justify:
        e.append([Sym("justify"), *[Sym(j) for j in justify.split()]])
    if hide:
        e.append([Sym("hide"), Sym("yes")])
    return e


def _prop(name: str, value: str, x: float, y: float, justify: str | None = None, hide: bool = False) -> list:
    return [Sym("property"), name, value, [Sym("at"), x, y, 0], _effects(justify, hide)]


def symbol_node(spec: SymbolSpec, layout: Layout) -> list:
    if not re.fullmatch(r"[^\s:/\\\"]+", spec.name):
        raise SymbolError(f"symbol name {spec.name!r} must not contain spaces, ':', '/', '\\' or quotes")
    x0, y0, x1, y1 = layout.body
    value = spec.value or spec.name
    # Reference/Value sit just above the body, unless that would cross a top pin:
    # then they move above the pin ends.
    text_y = y0 + FONT
    top_pins = [p for p in layout.pins if p.rot == 270]
    if top_pins:
        spans = [(x0, x0 + _text_w(spec.reference + "?")), (x1 - _text_w(value), x1)]
        if any(a - 1.5 <= p.x <= b + 1.5 for a, b in spans for p in top_pins):
            text_y = max(p.y for p in top_pins) + FONT
    ref_xy, val_xy, val_just = (x0, text_y), (x1, text_y), "right"
    if _text_w(spec.reference + "?") + _text_w(value) + 2 * CHAR_W > x1 - x0:
        ref_xy, val_xy, val_just = (x0, text_y + GRID), (x0, text_y), "left"
    node: list = [
        Sym("symbol"), spec.name,
        [Sym("pin_names"), [Sym("offset"), NAME_OFFSET]],
        [Sym("exclude_from_sim"), Sym("no")],
        [Sym("in_bom"), Sym("yes")],
        [Sym("on_board"), Sym("yes")],
        _prop("Reference", spec.reference, *ref_xy, "left"),
        _prop("Value", value, *val_xy, val_just),
        _prop("Footprint", spec.footprint, x0, y1 - FONT, "left", hide=True),
        _prop("Datasheet", spec.datasheet, 0, 0, hide=True),
        _prop("Description", spec.description, 0, 0, hide=True),
    ]
    if spec.keywords:
        node.append(_prop("ki_keywords", spec.keywords, 0, 0, hide=True))
    if spec.fp_filters:
        node.append(_prop("ki_fp_filters", spec.fp_filters, 0, 0, hide=True))
    node.append([
        Sym("symbol"), f"{spec.name}_0_1",
        [Sym("rectangle"), [Sym("start"), x0, y0], [Sym("end"), x1, y1],
         [Sym("stroke"), [Sym("width"), 0.254], [Sym("type"), Sym("default")]],
         [Sym("fill"), [Sym("type"), Sym("background")]]],
    ])
    unit: list = [Sym("symbol"), f"{spec.name}_1_1"]
    for pp in sorted(layout.pins, key=lambda q: natural_key(q.pin.number)):
        pin: list = [Sym("pin"), Sym(pp.type), Sym("line"),
                     [Sym("at"), pp.x, pp.y, pp.rot], [Sym("length"), pp.length]]
        if pp.hidden:
            pin.append([Sym("hide"), Sym("yes")])
        pin.append([Sym("name"), pp.pin.name, _effects()])
        pin.append([Sym("number"), pp.pin.number, _effects()])
        unit.append(pin)
    node.append(unit)
    node.append([Sym("embedded_fonts"), Sym("no")])
    return node


def make_symbol(spec: SymbolSpec) -> tuple[list, Layout, list[str]]:
    warnings = validate_pins(spec.pins)
    layout = layout_symbol(spec.pins)
    return symbol_node(spec, layout), layout, warnings + layout.warnings


def write_library(path: Path, symbols: list[list]) -> None:
    """Write symbols to a .kicad_sym, replacing same-named symbols if the file exists."""
    if path.exists():
        lib = loads(path.read_text(encoding="utf-8"))
        if not lib or lib[0] != "kicad_symbol_lib":
            raise SymbolError(f"{path} is not a KiCad symbol library")
    else:
        lib = [Sym("kicad_symbol_lib"), [Sym("version"), SYMBOL_LIB_VERSION],
               [Sym("generator"), "pcbai"], [Sym("generator_version"), "9.0"]]
    new_names = {s[1] for s in symbols}
    lib = [c for c in lib if not (isinstance(c, list) and c and c[0] == "symbol" and c[1] in new_names)]
    lib.extend(symbols)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(lib) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- checks

PAD_RE = re.compile(r'\(pad\s+"([^"]*)"\s+(\w+)')


def footprint_pad_numbers(kicad_mod: Path) -> set[str]:
    """Numbered (electrical) pads of a footprint."""
    text = kicad_mod.read_text(encoding="utf-8")
    return {num for num, kind in PAD_RE.findall(text) if num and kind != "np_thru_hole"}


def check_symbol_footprint(pins: list[Pin], kicad_mod: Path) -> list[str]:
    """Problems that would break the PCB update (pin with no pad, pad with no pin)."""
    pads = footprint_pad_numbers(kicad_mod)
    nums = {p.number for p in pins}
    problems = []
    if nums - pads:
        problems.append("symbol pins with no footprint pad: " + ", ".join(sorted(nums - pads, key=natural_key)))
    if pads - nums:
        problems.append("footprint pads with no symbol pin: " + ", ".join(sorted(pads - nums, key=natural_key)))
    return problems


def check_symbol_node(node: list) -> list[str]:
    """Structural checks on a written symbol: grid, overlaps, stacking."""
    problems = []
    positions: dict[tuple[float, float], list[list]] = {}
    for pin in walk(node, "pin"):
        at = find_all(pin, "at")[0]
        x, y = at[1], at[2]
        for v in (x, y):
            if abs(v / GRID - round(v / GRID)) > 1e-6:
                problems.append(f"pin {find_all(pin, 'number')[0][1]} at ({x}, {y}) is off the 100 mil grid")
                break
        positions.setdefault((round(x, 4), round(y, 4)), []).append(pin)
    for (x, y), group in positions.items():
        if len(group) > 1:
            names = {find_all(p, "name")[0][1] for p in group}
            visible = [p for p in group if not find_all(p, "hide")]
            if len(names) > 1:
                problems.append(f"different pins overlap at ({x}, {y}): {sorted(names)}")
            elif len(visible) != 1:
                problems.append(f"stacked pins at ({x}, {y}) need exactly one visible pin")
    return problems
