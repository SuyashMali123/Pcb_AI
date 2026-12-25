"""Circuit (parts + nets) -> KiCad schematic (.kicad_sch), and checks.

The circuit is described as data: parts (library symbol, value, footprint) and nets
(which pins connect). This module draws it the way a tidy hand-made schematic looks:
every connected pin gets a short wire and a net label or a power symbol, unused pins get
a no-connect flag, parts of one functional block are grouped under a title.

Checks run on the written file with KiCad itself:
  * ERC (kicad-cli sch erc): must report no errors;
  * netlist (kicad-cli sch export netlist): the connectivity KiCad sees must equal the
    intended nets, pin for pin.

Output is the KiCad 9 schematic format (20250114); library symbols are converted to
KiCad 9 syntax when embedded, so the file opens in KiCad 9 and 10.
"""

from __future__ import annotations

import copy
import json
import math
import re
import subprocess
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from pcbai.sexpr import Sym, dumps, find, find_all, loads, walk

SCH_VERSION = 20250114  # KiCad 9
GRID = 1.27
STUB = 2.54
NOTE_LINE = 2.54
FONT = 1.27
POWER_SYMBOLS = {"GND": "power:GND", "+3V3": "power:+3V3", "+5V": "power:+5V", "VBUS": "power:VBUS",
                 "+3.3V": "power:+3.3V", "+1V8": "power:+1V8", "+12V": "power:+12V", "GNDA": "power:GNDA"}
POWER_AS_GLOBAL_LABEL = True  # power nets on left/right pins: global label instead of a rotated power symbol
GROUND_NETS = {"GND", "GNDA", "GNDD", "GNDPWR"}
PAPER = [("A4", 297, 210), ("A3", 420, 297), ("A2", 594, 420), ("A1", 841, 594), ("A0", 1189, 841)]


class SchematicError(RuntimeError):
    pass


def new_uuid() -> str:
    return str(uuid.uuid4())


def snap(v: float, g: float = GRID) -> float:
    return round(round(v / g) * g, 4)


# ----------------------------------------------------------------- symbol libraries

KICAD10_ONLY = {"show_name", "do_not_autoplace", "in_pos_files", "duplicate_pin_numbers_are_jumpers"}


def to_kicad9(node: list) -> list:
    """Convert a KiCad 10 library symbol to KiCad 9 syntax (in place copy)."""
    out: list = []
    for child in node:
        if isinstance(child, list) and child:
            head = child[0]
            if head in KICAD10_ONLY:
                continue
            if head == "power":  # (power global) -> (power)
                out.append([Sym("power")])
                continue
            if head == "property":
                prop = to_kicad9(child)
                hide = find(prop, "hide")
                if hide is not None:
                    prop.remove(hide)
                    eff = find(prop, "effects")
                    if eff is not None and find(eff, "hide") is None:
                        eff.append([Sym("hide"), Sym("yes")])
                out.append(prop)
                continue
            out.append(to_kicad9(child))
        else:
            out.append(child)
    return out


@dataclass
class LibPin:
    number: str
    name: str
    type: str
    x: float
    y: float
    rot: int        # direction the pin points from its connection point towards the body
    hidden: bool


@dataclass
class LibSymbol:
    lib_id: str
    node: list                 # flattened, renamed to lib_id, KiCad 9 syntax
    pins: list[LibPin]
    props: dict[str, str]
    is_power: bool
    fields: dict[str, tuple[float, float, str, int]] = field(default_factory=dict)  # name -> (x, y, justify, angle)

    def node_flag(self, name: str) -> bool:
        f = find(self.node, name)
        return f is None or str(f[1]) == "yes"

    def text_boxes(self, values: dict[str, str]) -> list[tuple[float, float, float, float]]:
        """Screen-space boxes (relative to the origin) of the visible Reference/Value texts."""
        out = []
        for name, text in values.items():
            if name not in self.fields:
                continue
            fx, fy, just, angle = self.fields[name]
            wdt, sx, sy = len(text) * FONT * 0.75, fx, -fy
            if "left" in just:
                a0, a1 = 0.0, wdt
            elif "right" in just:
                a0, a1 = -wdt, 0.0
            else:
                a0, a1 = -wdt / 2, wdt / 2
            if angle in (90, 270):
                out.append((sx - FONT, sy - a1, sx + FONT, sy - a0))
            else:
                out.append((sx + a0, sy - FONT, sx + a1, sy + FONT))
        return out

    def body_box(self) -> tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax) in library coordinates (y up), graphics + pins."""
        xs: list[float] = []
        ys: list[float] = []
        for unit in find_all(self.node, "symbol"):
            for g in unit:
                if not isinstance(g, list):
                    continue
                for key in ("start", "end", "at", "center", "mid"):
                    for p in find_all(g, key):
                        if len(p) >= 3 and isinstance(p[1], (int, float)):
                            xs.append(p[1])
                            ys.append(p[2])
                for pts in find_all(g, "pts"):
                    for xy in find_all(pts, "xy"):
                        xs.append(xy[1])
                        ys.append(xy[2])
                if g[0] == "circle":
                    c, r = find(g, "center"), find(g, "radius")
                    if c and r:
                        xs += [c[1] - r[1], c[1] + r[1]]
                        ys += [c[2] - r[1], c[2] + r[1]]
        for p in self.pins:
            xs.append(p.x)
            ys.append(p.y)
        if not xs:
            return (-2.54, -2.54, 2.54, 2.54)
        return (min(xs), min(ys), max(xs), max(ys))


class SymbolLibrary:
    """Loads symbols from KiCad's installed libraries and extra .kicad_sym files."""

    def __init__(self, stock_dir: Path | None = None, extra: list[Path] | None = None):
        if stock_dir is None:
            from tests.sweep_symbols import stock_dir as find_stock
            stock_dir = find_stock()
        self.stock_dir = stock_dir
        self.extra = {p.stem: p for p in (extra or [])}
        self._libs: dict[str, dict[str, list]] = {}
        self._cache: dict[str, LibSymbol] = {}

    def _lib(self, name: str) -> dict[str, list]:
        if name not in self._libs:
            path = self.extra.get(name) or (self.stock_dir / f"{name}.kicad_sym" if self.stock_dir else None)
            if path is None or not path.exists():
                raise SchematicError(f"symbol library {name!r} not found")
            lib = loads(path.read_text(encoding="utf-8"))
            self._libs[name] = {s[1]: s for s in find_all(lib, "symbol")}
        return self._libs[name]

    @staticmethod
    def _flatten(syms: dict, sym_name: str, depth: int = 0) -> list:
        """A derived symbol (extends) as KiCad flattens it: the base's graphics and pins, the
        derived symbol's properties, except empty ones, which keep the base's value."""
        node = copy.deepcopy(syms[sym_name])
        ext = find(node, "extends")
        if ext is None or depth > 8:
            return node
        base = SymbolLibrary._flatten(syms, str(ext[1]), depth + 1)
        base_name = base[1]
        own_props = {p[1]: p for p in find_all(node, "property")}
        flat: list = [Sym("symbol"), sym_name]
        for child in base[2:]:
            if isinstance(child, list) and child and child[0] == "property" and child[1] in own_props:
                own = own_props.pop(child[1])
                flat.append(child if own[2] == "" and child[2] != "" else own)
            elif isinstance(child, list) and child and child[0] == "symbol":
                child[1] = str(child[1]).replace(base_name, sym_name, 1)
                flat.append(child)
            else:
                flat.append(child)
        flat.extend(own_props.values())
        return flat

    def get(self, lib_id: str) -> LibSymbol:
        if lib_id in self._cache:
            return self._cache[lib_id]
        if ":" not in lib_id:
            raise SchematicError(f"lib_id must look like Library:Symbol, got {lib_id!r}")
        lib_name, sym_name = lib_id.split(":", 1)
        syms = self._lib(lib_name)
        if sym_name not in syms:
            raise SchematicError(f"symbol {sym_name!r} not in library {lib_name!r}")
        node = self._flatten(syms, sym_name)
        node[1] = lib_id
        node = to_kicad9(node)
        pins: list[LibPin] = []
        for unit in find_all(node, "symbol"):
            parts = str(unit[1]).rsplit("_", 2)
            if len(parts) == 3 and parts[1] not in ("0", "1"):
                continue  # only unit 1 / common graphics are placed (single-unit use)
            for pin in find_all(unit, "pin"):
                at = find(pin, "at")
                pins.append(LibPin(str(find(pin, "number")[1]), str(find(pin, "name")[1]), str(pin[1]),
                                   float(at[1]), float(at[2]), int(at[3]) if len(at) > 3 else 0,
                                   find(pin, "hide") is not None))
        props = {p[1]: p[2] for p in find_all(node, "property")}
        fields: dict[str, tuple[float, float, str]] = {}
        for prop in find_all(node, "property"):
            at = find(prop, "at")
            eff = find(prop, "effects")
            just = find(eff, "justify") if eff is not None else None
            fields[prop[1]] = (float(at[1]), float(at[2]), " ".join(str(j) for j in just[1:]) if just else "",
                               int(at[3]) if len(at) > 3 else 0)
        sym = LibSymbol(lib_id, node, pins, props, find(node, "power") is not None, fields)
        self._cache[lib_id] = sym
        return sym


# ----------------------------------------------------------------------- circuit

@dataclass
class Part:
    ref: str
    lib_id: str
    value: str
    footprint: str = ""
    block: str = "main"
    fields: dict[str, str] = field(default_factory=dict)
    datasheet: str = ""
    alternates: dict[str, str] = field(default_factory=dict)   # pin number -> alternate function shown
    in_bom: bool | None = None                                 # None: as the library symbol says


@dataclass
class Circuit:
    name: str
    parts: dict[str, Part] = field(default_factory=dict)
    nets: dict[str, set[tuple[str, str]]] = field(default_factory=dict)   # net -> {(ref, pin number)}
    no_connects: set[tuple[str, str]] = field(default_factory=set)
    flag_nets: set[str] = field(default_factory=set)                     # extra nets that need PWR_FLAG
    nc_nets: dict[str, set[tuple[str, str]]] = field(default_factory=dict)   # KiCad's unconnected-(...) nets
    blocks: dict[str, str] = field(default_factory=dict)                 # block id -> title
    block_notes: dict[str, list[str]] = field(default_factory=dict)      # block id -> design notes
    notes: list[str] = field(default_factory=list)
    _lib: SymbolLibrary | None = None
    _counters: dict[str, int] = field(default_factory=dict)

    def lib(self) -> SymbolLibrary:
        if self._lib is None:
            self._lib = SymbolLibrary()
        return self._lib

    def add(self, prefix: str, lib_id: str, value: str, footprint: str = "", block: str = "main",
            ref: str | None = None, **fields: str) -> str:
        sym = self.lib().get(lib_id)  # fail early on unknown symbols
        if ref is None:
            n = self._counters.get(prefix, 0) + 1
            while f"{prefix}{n}" in self.parts:
                n += 1
            self._counters[prefix] = n
            ref = f"{prefix}{n}"
        if ref in self.parts:
            raise SchematicError(f"duplicate reference {ref}")
        fp = footprint or sym.props.get("Footprint", "")
        self.parts[ref] = Part(ref, lib_id, value, fp, block, dict(fields), sym.props.get("Datasheet", ""))
        return ref

    def pins_of(self, ref: str, pin: str) -> list[str]:
        """Pin numbers for a pin number or name ('VIN' -> all pins named VIN)."""
        sym = self.lib().get(self.parts[ref].lib_id)
        by_num = [p.number for p in sym.pins if p.number == pin]
        if by_num:
            return by_num
        names = [p.number for p in sym.pins if p.name == pin or re.sub(r"~\{([^}]*)\}", r"\1", p.name) == pin]
        if not names:
            raise SchematicError(f"{ref} ({self.parts[ref].lib_id}) has no pin {pin!r}; pins: "
                                 + ", ".join(f"{p.number}:{p.name}" for p in sym.pins))
        return names

    def connect(self, net: str, *pins: tuple[str, str]) -> None:
        for ref, pin in pins:
            if ref not in self.parts:
                raise SchematicError(f"unknown part {ref}")
            for num in self.pins_of(ref, pin):
                for other, members in self.nets.items():
                    if other != net and (ref, num) in members:
                        raise SchematicError(f"{ref} pin {num} already on net {other}, cannot add to {net}")
                self.nets.setdefault(net, set()).add((ref, num))

    def no_connect(self, ref: str, *pins: str) -> None:
        for pin in pins:
            for num in self.pins_of(ref, pin):
                self.no_connects.add((ref, num))

    def net_of(self, ref: str, num: str) -> str | None:
        for net, members in self.nets.items():
            if (ref, num) in members:
                return net
        return None

    def unconnected(self) -> list[tuple[str, str, str]]:
        """Visible pins with neither a net nor a no-connect flag."""
        out = []
        for ref, part in self.parts.items():
            sym = self.lib().get(part.lib_id)
            if sym.is_power:
                continue
            positions: dict[tuple[float, float], list[LibPin]] = {}
            for p in sym.pins:
                positions.setdefault((p.x, p.y), []).append(p)
            for group in positions.values():
                if any(self.net_of(ref, p.number) or (ref, p.number) in self.no_connects for p in group):
                    continue
                out.append((ref, group[0].number, group[0].name))
        return out


# ------------------------------------------------------------------------ layout

def _transform(x: float, y: float, rot: int) -> tuple[float, float]:
    """Library offset -> schematic offset (y down) for a symbol rotated by rot (CCW)."""
    sx, sy = x, -y
    if rot == 90:
        return sy, -sx
    if rot == 180:
        return -sx, -sy
    if rot == 270:
        return -sy, sx
    return sx, sy


OUTWARD = {0: (-1, 0), 180: (1, 0), 90: (0, 1), 270: (0, -1)}  # lib pin rot -> outward on screen (y down)


@dataclass
class Placed:
    ref: str
    x: float
    y: float
    w: float
    h: float


def _label_len(text: str) -> float:
    return len(text) * FONT * 0.8 + 2.0


def part_extent(circ: Circuit, ref: str) -> tuple[float, float, float, float]:
    """Space a part needs around its origin (left, top, right, bottom), screen coords,
    including stubs, labels and power symbols."""
    sym = circ.lib().get(circ.parts[ref].lib_id)
    x0, y0, x1, y1 = sym.body_box()
    left, top, right, bottom = -x0, y1, x1, -y0   # y up -> screen
    for p in sym.pins:
        net = circ.net_of(ref, p.number)
        if net is None:
            continue
        dx, dy = OUTWARD.get(p.rot, (0, 0))
        reach = STUB + (5.0 if net in POWER_SYMBOLS else _label_len(net))
        px, py = p.x, -p.y
        if dx < 0:
            left = max(left, -px + reach)
        elif dx > 0:
            right = max(right, px + reach)
        elif dy < 0:
            top = max(top, -py + reach)
        else:
            bottom = max(bottom, py + reach)
    part = circ.parts[ref]
    for bx0, by0, bx1, by1 in sym.text_boxes({"Reference": part.ref, "Value": part.value}):
        left, right = max(left, -bx0), max(right, bx1)
        top, bottom = max(top, -by0), max(bottom, by1)
    return left + 2.54, top + 2.54, right + 2.54, bottom + 2.54


def _block_layout(circ: Circuit, block: str, block_width: float) -> tuple[dict[str, tuple[float, float]], float, float]:
    """Shelf-pack one block's parts; returns local origins and the block size."""
    refs = [r for r, p in circ.parts.items() if p.block == block]
    # biggest part first (the IC), then the rest in insertion order
    refs.sort(key=lambda r: -len(circ.lib().get(circ.parts[r].lib_id).pins))
    x, y, shelf_h, w_used = 0.0, 10.0, 0.0, 0.0
    local: dict[str, tuple[float, float]] = {}
    for r in refs:
        le, to, ri, bo = part_extent(circ, r)
        w, h = le + ri, to + bo
        if x > 0 and x + w > block_width:
            x, y, shelf_h = 0.0, y + shelf_h, 0.0
        local[r] = (x + le, y + to)
        x += w
        w_used = max(w_used, x)
        shelf_h = max(shelf_h, h)
    notes = circ.block_notes.get(block, [])
    note_w = max((len(n) * FONT * 0.72 for n in notes), default=0)
    title_w = len(circ.blocks.get(block, block)) * 2.0 * 0.95
    bw = max(w_used, 40.0, note_w, title_w)
    bh = y + shelf_h + (NOTE_LINE * len(notes) + 3 if notes else 0)
    return local, bw, bh


def layout(circ: Circuit, block_width: float = 150.0) -> tuple[dict[str, Placed], list[tuple], str]:
    """Place parts block by block; blocks are packed in rows on the smallest paper that fits."""
    order = list(dict.fromkeys(p.block for p in circ.parts.values()))
    blocks = {b: _block_layout(circ, b, block_width) for b in order}
    margin, gap, bottom_reserve = 15.0, 8.0, 30.0   # bottom: power flags (title block is at the right)
    for name, pw, ph in PAPER:
        row_w = pw - 2 * margin
        if any(bw > row_w for _l, bw, _h in blocks.values()) and name != "A0":
            continue
        placed: dict[str, tuple[float, float]] = {}
        cx, cy, row_h = margin, margin + 5, 0.0
        for b in order:
            _local, bw, bh = blocks[b]
            if cx > margin and cx + bw > margin + row_w:
                cx, cy, row_h = margin, cy + row_h + gap, 0.0
            placed[b] = (cx, cy)
            cx += bw + gap
            row_h = max(row_h, bh)
        if cy + row_h + bottom_reserve <= ph or name == "A0":
            break
    positions: dict[str, Placed] = {}
    frames: list[tuple] = []
    for b in order:
        local, bw, bh = blocks[b]
        bx, by = placed[b]
        for r, (lx, ly) in local.items():
            positions[r] = Placed(r, snap(bx + lx, 2.54), snap(by + ly, 2.54), 0, 0)
        frames.append((b, circ.blocks.get(b, b), bx, by, bw, bh))
    return positions, frames, name


# ------------------------------------------------------------------------ writer

def _effects(justify: str | None = None, hide: bool = False, size: float = FONT) -> list:
    e: list = [Sym("effects"), [Sym("font"), [Sym("size"), size, size]]]
    if justify:
        e.append([Sym("justify"), *[Sym(j) for j in justify.split()]])
    if hide:
        e.append([Sym("hide"), Sym("yes")])
    return e


def _prop(name: str, value: str, x: float, y: float, hide: bool = False, justify: str | None = None,
          angle: int = 0) -> list:
    return [Sym("property"), name, value, [Sym("at"), snap(x, 0.01), snap(y, 0.01), angle], _effects(justify, hide)]


class _Writer:
    def __init__(self, circ: Circuit):
        self.circ = circ
        self.root = new_uuid()
        self.items: list[list] = []
        self.lib_symbols: dict[str, list] = {}
        self.pwr_n = 0

    def instance(self, lib_id: str, ref: str, value: str, x: float, y: float, rot: int = 0,
                 footprint: str = "", datasheet: str = "", fields: dict[str, str] | None = None,
                 power: bool = False, alternates: dict[str, str] | None = None, bom: bool | None = None) -> None:
        sym = self.circ.lib().get(lib_id)
        self.lib_symbols.setdefault(lib_id, sym.node)
        x0, y0, x1, y1 = sym.body_box()
        lib_bom = find(sym.node, "in_bom")
        in_bom = (not power) and (bom if bom is not None else (lib_bom is None or str(lib_bom[1]) == "yes"))
        node: list = [Sym("symbol"), [Sym("lib_id"), lib_id], [Sym("at"), x, y, rot], [Sym("unit"), 1],
                      [Sym("exclude_from_sim"), Sym("no")], [Sym("in_bom"), Sym("yes" if in_bom else "no")],
                      [Sym("on_board"), Sym("no" if power else "yes")], [Sym("dnp"), Sym("no")],
                      [Sym("uuid"), new_uuid()]]
        if power:
            lx, ly, _j, _a = sym.fields.get("Value", (0, 3.556 if y1 > 0.5 else -3.81, "", 0))
            vx, vy = _transform(lx, ly, rot)
            node += [_prop("Reference", ref, x, y, hide=True), _prop("Value", value, x + vx, y + vy),
                     _prop("Footprint", "", x, y, hide=True), _prop("Datasheet", "", x, y, hide=True)]
        else:
            rx, ry, rj, ra = sym.fields.get("Reference", (x1 + 1.27, y1 + 1.27, "left", 0))
            vx, vy, vj, va = sym.fields.get("Value", (x1 + 1.27, y1 - 1.27, "left", 0))
            node += [_prop("Reference", ref, x + rx, y - ry, justify=rj or None, angle=ra),
                     _prop("Value", value, x + vx, y - vy, justify=vj or None, angle=va),
                     _prop("Footprint", footprint, x, y, hide=True),
                     _prop("Datasheet", datasheet or "~", x, y, hide=True)]
            for k, v in (fields or {}).items():
                node.append(_prop(k, v, x, y, hide=True))
        alts = alternates or {}
        for p in sym.pins:
            pin: list = [Sym("pin"), p.number, [Sym("uuid"), new_uuid()]]
            if p.number in alts:
                pin.append([Sym("alternate"), alts[p.number]])
            node.append(pin)
        node.append([Sym("instances"), [Sym("project"), self.circ.name,
                     [Sym("path"), f"/{self.root}", [Sym("reference"), ref], [Sym("unit"), 1]]]])
        self.items.append(node)

    def wire(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.items.append([Sym("wire"), [Sym("pts"), [Sym("xy"), x1, y1], [Sym("xy"), x2, y2]],
                           [Sym("stroke"), [Sym("width"), 0], [Sym("type"), Sym("default")]],
                           [Sym("uuid"), new_uuid()]])

    def label(self, net: str, x: float, y: float, outward: tuple[int, int], kind: str = "label") -> None:
        angle, just = {(-1, 0): (180, "right bottom"), (1, 0): (0, "left bottom"),
                       (0, -1): (90, "left bottom"), (0, 1): (270, "right bottom")}[outward]
        if kind == "global_label":
            just = just.split()[0]
            self.items.append([Sym("global_label"), net, [Sym("shape"), Sym("passive")],
                               [Sym("at"), x, y, angle], [Sym("fields_autoplaced"), Sym("yes")],
                               _effects(just), [Sym("uuid"), new_uuid()]])
            return
        self.items.append([Sym("label"), net, [Sym("at"), x, y, angle], _effects(just), [Sym("uuid"), new_uuid()]])

    def power(self, net: str, x: float, y: float, outward: tuple[int, int]) -> None:
        lib_id = POWER_SYMBOLS[net]
        down = net in GROUND_NETS  # ground symbols hang below their pin, supplies stand above
        rot = {True: {(0, 1): 0, (1, 0): 90, (0, -1): 180, (-1, 0): 270},
               False: {(0, -1): 0, (-1, 0): 90, (0, 1): 180, (1, 0): 270}}[down][outward]
        self.pwr_n += 1
        self.instance(lib_id, f"#PWR{self.pwr_n:03d}", net, x, y, rot, power=True)

    def junction(self, x: float, y: float) -> None:
        self.items.append([Sym("junction"), [Sym("at"), x, y], [Sym("diameter"), 0], [Sym("color"), 0, 0, 0, 0],
                           [Sym("uuid"), new_uuid()]])

    def no_connect(self, x: float, y: float) -> None:
        self.items.append([Sym("no_connect"), [Sym("at"), x, y], [Sym("uuid"), new_uuid()]])

    def text(self, s: str, x: float, y: float, size: float = 2.0) -> None:
        self.items.append([Sym("text"), s, [Sym("exclude_from_sim"), Sym("no")], [Sym("at"), x, y, 0],
                           _effects("left bottom", size=size), [Sym("uuid"), new_uuid()]])

    def rect(self, x: float, y: float, w: float, h: float) -> None:
        self.items.append([Sym("rectangle"), [Sym("start"), x, y], [Sym("end"), x + w, y + h],
                           [Sym("stroke"), [Sym("width"), 0], [Sym("type"), Sym("dash")]],
                           [Sym("fill"), [Sym("type"), Sym("none")]], [Sym("uuid"), new_uuid()]])


def _terminate(w: "_Writer", stubs: list[tuple[str, int, int, float, float]]) -> None:
    """Label or power-symbol every stub end. Neighbouring top/bottom pins on the same net
    share one symbol: their stub ends are joined by a wire (junction dots in between)."""
    chains: list[list[tuple[str, int, int, float, float]]] = []

    def between(a: tuple, ex: float, ey: float) -> bool:
        """Another pin's stub end on the wire from a to (ex, ey): joining would short it."""
        return any(abs(o[4] - ey) < 1e-6 and min(a[3], ex) + 1e-6 < o[3] < max(a[3], ex) - 1e-6
                   for o in stubs)
    for st in sorted(stubs, key=lambda t: (t[0], t[1], t[2], t[4], t[3])):
        net, dx, dy, ex, ey = st
        last = chains[-1][-1] if chains else None
        if (dx == 0 and last is not None and last[0] == net and last[1] == 0 and last[2] == dy
                and abs(last[4] - ey) < 1e-6 and ex - last[3] <= 2 * 2.54 + 1e-6
                and not between(last, ex, ey)):
            chains[-1].append(st)
        else:
            chains.append([st])
    for chain in chains:
        net, dx, dy, ex, ey = chain[0]
        for a, b in zip(chain, chain[1:]):
            w.wire(a[3], a[4], b[3], b[4])
        for mid in chain[1:-1]:
            w.junction(mid[3], mid[4])
        if net in POWER_SYMBOLS and (dx == 0 or not POWER_AS_GLOBAL_LABEL):
            w.power(net, ex, ey, (dx, dy))
        elif net in POWER_SYMBOLS:
            w.label(net, ex, ey, (dx, dy), kind="global_label")
        else:
            w.label(net, ex, ey, (dx, dy))


def write_schematic(circ: Circuit, path: Path, title: str = "", company: str = "", rev: str = "1") -> Path:
    """Draw the circuit into a .kicad_sch (and a minimal .kicad_pro next to it)."""
    bad = circ.unconnected()
    if bad:
        raise SchematicError("pins with no net and no no-connect flag: "
                             + ", ".join(f"{r}.{n}({name})" for r, n, name in bad[:20]))
    positions, frames, paper = layout(circ)
    w = _Writer(circ)
    for (blk, btitle, bx, by, bw, bh) in frames:
        w.rect(bx - 3, by, bw + 6, bh + 4)
        w.text(btitle, bx, by + 6, 2.0)
        for i, note in enumerate(circ.block_notes.get(blk, [])):
            w.text(note, bx, by + bh - NOTE_LINE * (len(circ.block_notes[blk]) - i - 1), 1.27)
    for ref, part in circ.parts.items():
        pl = positions[ref]
        sym = circ.lib().get(part.lib_id)
        w.instance(part.lib_id, ref, part.value, pl.x, pl.y, 0, part.footprint, part.datasheet, part.fields,
                   alternates=part.alternates, bom=part.in_bom)
        done: set[tuple[float, float]] = set()
        stubs: list[tuple[str, int, int, float, float]] = []   # net, dx, dy, stub end x, y
        for p in sym.pins:
            key = (p.x, p.y)
            if key in done:
                continue
            group = [q for q in sym.pins if (q.x, q.y) == key]
            net = next((circ.net_of(ref, q.number) for q in group if circ.net_of(ref, q.number)), None)
            px, py = pl.x + p.x, pl.y - p.y
            if net is None:
                if any((ref, q.number) in circ.no_connects for q in group):
                    w.no_connect(px, py)
                    done.add(key)
                continue
            done.add(key)
            dx, dy = OUTWARD.get(p.rot, (0, 1))
            ex, ey = px + dx * STUB, py + dy * STUB
            w.wire(px, py, ex, ey)
            stubs.append((net, dx, dy, ex, ey))
        _terminate(w, stubs)
    # PWR_FLAG on supply nets that no power output drives (connectors, regulators' sense pins)
    driven = set()
    for net, members in circ.nets.items():
        for ref, num in members:
            sym = circ.lib().get(circ.parts[ref].lib_id)
            if any(p.number == num and p.type == "power_out" for p in sym.pins):
                driven.add(net)
    fx = 30.48
    fy = snap(max((f[3] + f[5] for f in frames), default=30) + 14, 2.54)
    flag_nets = [n for n in circ.nets if n not in driven and (n in POWER_SYMBOLS or n in circ.flag_nets)]
    for net in flag_nets:
        w.pwr_n += 1
        flag = f"#FLG{w.pwr_n:03d}"
        if net in GROUND_NETS:
            w.instance("power:PWR_FLAG", flag, "PWR_FLAG", fx, fy, 0, power=True)
            w.wire(fx, fy, fx, fy + STUB)
            w.power(net, fx, fy + STUB, (0, 1))
        else:
            if net in POWER_SYMBOLS:
                w.power(net, fx, fy, (0, -1))
            else:
                w.label(net, fx, fy, (0, -1))
            w.wire(fx, fy, fx, fy + STUB)
            w.instance("power:PWR_FLAG", flag, "PWR_FLAG", fx, fy + STUB, 180, power=True)
        fx += 20.32
    if flag_nets:
        w.text("Power flags: these nets are fed from outside the sheet (connector, regulator)", 25, fy - 6.5, 1.5)

    title_block = [Sym("title_block"), [Sym("title"), title or circ.name], [Sym("rev"), rev]]
    if company:
        title_block.append([Sym("company"), company])
    for i, note in enumerate(reversed(circ.notes[:4]), 1):  # KiCad prints comment 1 lowest
        title_block.append([Sym("comment"), i, note[:120]])
    sch: list = [Sym("kicad_sch"), [Sym("version"), SCH_VERSION], [Sym("generator"), "pcbai"],
                 [Sym("generator_version"), "9.0"], [Sym("uuid"), w.root], [Sym("paper"), paper],
                 title_block, [Sym("lib_symbols"), *w.lib_symbols.values()], *w.items,
                 [Sym("sheet_instances"), [Sym("path"), "/", [Sym("page"), "1"]]],
                 [Sym("embedded_fonts"), Sym("no")]]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(sch) + "\n", encoding="utf-8")
    pro = path.with_suffix(".kicad_pro")
    if not pro.exists():
        pro.write_text(json.dumps({"meta": {"filename": pro.name, "version": 1}}, indent=2) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------------ checks

def export_svg(sch: Path, out_dir: Path) -> Path:
    """Plot the schematic to SVG with kicad-cli (for previews)."""
    from pcbai.kicad import kicad_cli_command

    cmd = kicad_cli_command([sch.parent, out_dir])
    if cmd is None:
        raise SchematicError("kicad-cli not found (install KiCad 9+)")
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd + ["sch", "export", "svg", "-o", str(out_dir.resolve()), str(sch.resolve())],
                   capture_output=True, text=True, timeout=300)
    svg = out_dir / f"{sch.stem}.svg"
    if not svg.exists():
        raise SchematicError("SVG export failed")
    return svg


def run_erc(sch: Path) -> tuple[list[dict], str]:
    """KiCad ERC; returns (violations, raw log)."""
    from pcbai.kicad import kicad_cli_command

    cmd = kicad_cli_command([sch.parent])
    if cmd is None:
        raise SchematicError("kicad-cli not found (install KiCad 9+)")
    with tempfile.TemporaryDirectory(prefix="pcbai_erc_", dir=sch.parent) as tmp:
        out = Path(tmp) / "erc.json"
        proc = subprocess.run(cmd + ["sch", "erc", "--format", "json", "--severity-all", "-o", str(out.resolve()),
                                     str(sch.resolve())], capture_output=True, text=True, timeout=300)
        if not out.exists():
            raise SchematicError(f"ERC did not run: {proc.stdout}{proc.stderr}")
        data = json.loads(out.read_text(encoding="utf-8"))
    violations = []
    for sheet in data.get("sheets", []):
        for v in sheet.get("violations", []):
            violations.append(v)
    return violations, proc.stdout + proc.stderr


def export_netlist(sch: Path) -> dict[str, set[tuple[str, str]]]:
    """Connectivity as KiCad sees it: net name -> {(ref, pin)}."""
    from pcbai.kicad import kicad_cli_command

    cmd = kicad_cli_command([sch.parent])
    if cmd is None:
        raise SchematicError("kicad-cli not found (install KiCad 9+)")
    with tempfile.TemporaryDirectory(prefix="pcbai_net_", dir=sch.parent) as tmp:
        out = Path(tmp) / "net.net"
        proc = subprocess.run(cmd + ["sch", "export", "netlist", "--format", "kicadsexpr", "-o", str(out.resolve()),
                                     str(sch.resolve())], capture_output=True, text=True, timeout=300)
        if not out.exists():
            raise SchematicError(f"netlist export failed: {proc.stdout}{proc.stderr}")
        tree = loads(out.read_text(encoding="utf-8"))
    nets: dict[str, set[tuple[str, str]]] = {}
    for net in walk(tree, "net"):
        name = find(net, "name")
        if name is None:
            continue
        nodes = {(str(find(n, "ref")[1]), str(find(n, "pin")[1])) for n in find_all(net, "node")}
        nets[str(name[1])] = nodes
    return nets


def compare_netlists(circ: Circuit, actual: dict[str, set[tuple[str, str]]]) -> list[str]:
    """Every intended net must appear in KiCad's netlist with exactly the same pins."""
    problems = []
    real_parts = {r for r in circ.parts}
    act_sets = {frozenset(p for p in pins if p[0] in real_parts): name for name, pins in actual.items()}
    act_sets.pop(frozenset(), None)
    for net, pins in circ.nets.items():
        want = frozenset(pins)
        if want in act_sets:
            continue
        # find what KiCad did with these pins
        found = {act_sets[s] for s in act_sets if s & want}
        problems.append(f"net {net}: KiCad connects these pins differently ({', '.join(sorted(found))})")
    intended = {frozenset(p) for p in circ.nets.values()}
    for pins, name in act_sets.items():
        if len(pins) > 1 and pins not in intended:
            problems.append(f"unexpected KiCad net {name}: {sorted(pins)}")
    return problems
