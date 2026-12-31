"""Board builder that runs inside KiCad's own Python (needs `pcbnew`, stdlib only).

    python3 board.py place  plan.json   # footprints, nets, placement, outline, planes -> .kicad_pcb + .dsn
    python3 board.py import plan.json   # routed .ses -> tracks/vias, zone fill, tidy silkscreen

The plan (JSON) is written by pcbai/pcb.py. Placement is deterministic:
  1. mounting holes at the corners, edge connectors flush with the board edge
     (their footprint's "PCB Edge" marker on the outline);
  2. each schematic block becomes a cluster: its main part, then every support part as
     close as possible to the pin it serves (decoupling capacitor next to its own supply
     pin, feedback divider next to FB, ...), rotated so the connecting pad faces that pin;
  3. clusters are placed on the board where their connections to already placed
     clusters are shortest; temperature sensors keep away from regulators.
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import sys

import pcbnew

import layout_check

# KiCad's SWIG objects removed from a board must not be freed by Python (double free in some
# builds): keep them referenced, no cyclic GC, and leave with os._exit after saving.
gc.disable()
_KEEP: list = []

MM = pcbnew.FromMM
SPACING = 0.5          # courtyard to courtyard inside a cluster, mm
CLUSTER_GAP = 1.5      # between clusters (routing channels), mm
GRID = 0.25
FP_DIRS = [os.environ.get("KICAD10_FOOTPRINT_DIR"), os.environ.get("KICAD9_FOOTPRINT_DIR"),
           "/app/extensions/Library/footprints", "/usr/share/kicad/footprints",
           "/usr/local/share/kicad/footprints", "/Applications/KiCad/KiCad.app/Contents/SharedSupport/footprints",
           "C:/Program Files/KiCad/10.0/share/kicad/footprints", "C:/Program Files/KiCad/9.0/share/kicad/footprints"]
GROUND = {"GND", "GNDA", "GNDD", "GNDPWR"}
COURTYARD_MARGIN = 0.2  # mm a courtyard extends past the copper, at least (IPC nominal 0.25)
FINE_PITCH = 0.65        # mm between pad centres: a fine-pitch IC (QFN/QFP/TSSOP)
SUPPLY_STUB_MM = 0.6     # mm a fine-pitch supply pin's escape stub reaches past the pad tip
ESCAPE_BAND_MM = 1.0     # mm past a fine-pitch signal pin's tip kept free of other nets' plane vias
ESCAPE_PLACE_MM = 1.6    # mm past it kept free of other nets' parts: beyond the first ring of parts
BGA_MAX_PITCH = 1.0      # mm: a grid of round SMD balls at this pitch or less is a BGA
BGA_CLEARANCE = 0.1      # mm inside a BGA's courtyard (a local DRC rule; JLCPCB's minimum is 0.09)
VIP_PITCH = 0.8          # mm: below this a dog-bone via does not fit between balls; via in pad instead
SILK_SHIFTS = (0.0, -0.6, 0.6, -1.2, 1.2)   # mm a reference may slide along its part's side
ALIGN_SLACK_MM = 0.05    # mm a decoupling capacitor may come into a neighbour pin's escape band
LANE_MM = 2.5         # how far in front of an IC's pair pins other parts stay clear
LANE_COST = 15.0      # placement cost of a part sitting in such a lane (mm of extra distance)


def mm(v: int) -> float:
    return pcbnew.ToMM(v)


def load_fp(fp_id: str, libs: dict[str, str]):
    lib, name = fp_id.split(":", 1)
    dirs = [libs[lib]] if lib in libs else [os.path.join(d, lib + ".pretty") for d in FP_DIRS if d]
    for d in dirs:
        if os.path.exists(os.path.join(d, name + ".kicad_mod")):
            fp = pcbnew.FootprintLoad(d, name)
            if fp is not None:
                fp.SetFPID(pcbnew.LIB_ID(lib, name))
                return fp
    raise SystemExit(f"footprint {fp_id} not found (searched {', '.join(dirs)})")


# ----------------------------------------------------------------------------- geometry

def pair_flips(a_pads, a_center, b_pads, b_center) -> bool:
    """True if a differential pair leaving part A (P, N pad xy) and entering part B would have to
    cross: the pins' order across A's exit direction differs from their order across the
    direction the pair arrives at B in (a turn never swaps it). Exit = outward from the part's
    centre (of the courtyard) across the pins."""
    def out(pads, c, other):
        # across the two pins, on the side away from the body's centre (towards the other part
        # when the pins sit on a line through the centre)
        vx, vy = pads[0][0] - pads[1][0], pads[0][1] - pads[1][1]
        nx, ny = -vy, vx
        mx, my = (pads[0][0] + pads[1][0]) / 2, (pads[0][1] + pads[1][1]) / 2
        d = nx * (mx - c[0]) + ny * (my - c[1])
        if abs(d) < 0.05 * math.hypot(nx, ny):
            d = nx * (other[0] - mx) + ny * (other[1] - my)
        return (nx, ny) if d >= 0 else (-nx, -ny)

    def order(pads, heading):
        vx, vy = pads[0][0] - pads[1][0], pads[0][1] - pads[1][1]
        return vx * -heading[1] + vy * heading[0] >= 0
    da, db = out(a_pads, a_center, b_center), out(b_pads, b_center, a_center)
    return order(a_pads, da) != order(b_pads, (-db[0], -db[1]))


class Part:
    def __init__(self, ref: str, fp, block: str):
        self.ref, self.fp, self.block = ref, fp, block
        self.geo: dict[int, tuple[tuple[float, float, float, float], dict[str, tuple[float, float]]]] = {}
        self.outer: dict[int, tuple[float, float, float, float]] = {}
        self.pext: dict[int, dict[str, tuple[float, float]]] = {}      # pad half sizes per rotation
        for rot in (0, 90, 180, 270):
            fp.SetPosition(pcbnew.VECTOR2I(0, 0))
            fp.SetOrientationDegrees(rot)
            if hasattr(fp, "BuildCourtyardCaches"):
                fp.BuildCourtyardCaches()
            cy = fp.GetCourtyard(pcbnew.F_CrtYd)
            bb = cy.BBox() if cy.OutlineCount() else fp.GetBoundingBox(False)
            box = (mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom()))
            pads: dict[str, tuple[float, float]] = {}
            ext: dict[str, tuple[float, float]] = {}
            for pad in fp.Pads():
                if pad.GetNumber() and pad.GetNumber() not in pads:
                    pads[pad.GetNumber()] = (mm(pad.GetPosition().x), mm(pad.GetPosition().y))
                    pb = pad.GetBoundingBox()
                    ext[pad.GetNumber()] = (mm(pb.GetWidth()) / 2, mm(pb.GetHeight()) / 2)
            self.geo[rot] = (box, pads)
            self.pext[rot] = ext
            sx = [box]                         # courtyard and silkscreen: what must stay on the board
            for g in fp.GraphicalItems():
                if g.GetLayer() in (pcbnew.F_SilkS, pcbnew.B_SilkS) and not isinstance(g, pcbnew.PCB_TEXT):
                    gb = g.GetBoundingBox()
                    sx.append((mm(gb.GetLeft()), mm(gb.GetTop()), mm(gb.GetRight()), mm(gb.GetBottom())))
            self.outer[rot] = (min(q[0] for q in sx), min(q[1] for q in sx), max(q[2] for q in sx), max(q[3] for q in sx))
        fp.SetOrientationDegrees(0)
        self.x = self.y = 0.0
        self.rot = 0
        self.placed = False
        self.n_pads = len({p.GetNumber() for p in fp.Pads() if p.GetNumber()})

    def box(self, x: float | None = None, y: float | None = None, rot: int | None = None):
        x = self.x if x is None else x
        y = self.y if y is None else y
        (x0, y0, x1, y1), _ = self.geo[self.rot if rot is None else rot]
        return (x + x0, y + y0, x + x1, y + y1)

    def copper(self, x: float | None = None, y: float | None = None, rot: int | None = None):
        """The box around the part's pads (its copper), at a position."""
        r = self.rot if rot is None else rot
        x = self.x if x is None else x
        y = self.y if y is None else y
        pads, ext = self.geo[r][1], self.pext.get(r, {})
        if not ext:
            return _copper(self.box(x, y, r))
        return (x + min(pads[n][0] - ext[n][0] for n in ext), y + min(pads[n][1] - ext[n][1] for n in ext),
                x + max(pads[n][0] + ext[n][0] for n in ext), y + max(pads[n][1] + ext[n][1] for n in ext))

    def center(self, x: float | None = None, y: float | None = None, rot: int | None = None):
        b = self.box(x, y, rot)
        return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)

    def pad(self, num: str, x: float | None = None, y: float | None = None, rot: int | None = None):
        _, pads = self.geo[self.rot if rot is None else rot]
        px, py = pads[num]
        return ((self.x if x is None else x) + px, (self.y if y is None else y) + py)

    def edge_marker(self) -> float | None:
        """Local y of the footprint's 'PCB Edge' marker (rotation 0), if it has one."""
        for item in self.fp.GraphicalItems():
            if isinstance(item, pcbnew.PCB_TEXT) and "edge" in item.GetText().lower():
                return mm(item.GetPosition().y - self.fp.GetPosition().y)
        return None


def _mate_key(net: str) -> str:
    """A net name without its P/N or +/- suffix: the two lines of one pair share it."""
    return re.sub(r"(_?[PN]|[+-])$", "", net)


def overlaps(a, b, gap: float = SPACING) -> bool:
    return not (a[2] + gap <= b[0] or b[2] + gap <= a[0] or a[3] + gap <= b[1] or b[3] + gap <= a[1])


def _copper(box, margin: float = COURTYARD_MARGIN):
    """A part's copper from its courtyard box: the lanes already hold the pair's tracks and their
    clearance, so only the pads must stay out of them, not the courtyard margin around them."""
    return (box[0] + margin, box[1] + margin, box[2] - margin, box[3] - margin)


def inside(a, area) -> bool:
    return a[0] >= area[0] and a[1] >= area[1] and a[2] <= area[2] and a[3] <= area[3]


# ----------------------------------------------------------------------------- placement

class Placer:
    # the crowded-IC rules (a second placement, tried when the first one does not route clean):
    # small parts keep off fine-pitch pins' escapes, pull-ups go by their signal end alone, load
    # capacitors sit at their crystal
    crowded = False

    def __init__(self, plan: dict, parts: dict[str, Part], pad_net: dict[tuple[str, str], str]):
        b = plan["board"]
        self.crowded = plan.get("placement") == "crowded"
        self.x0, self.y0 = 100.0, 100.0
        self.w, self.h = float(b["width"]), float(b["height"])
        e = float(b.get("edge_clearance", 0.5))
        self.area = (self.x0 + e, self.y0 + e, self.x0 + self.w - e, self.y0 + self.h - e)
        self.parts, self.pad_net = parts, pad_net
        self.plan = plan
        self.obstacles: list[tuple[float, float, float, float]] = []
        self.farads = {q["ref"]: layout_check.farads(q.get("value", "")) or 0.0 for q in plan.get("parts", [])}
        self.net_parts: dict[str, set[str]] = {}
        for (ref, _num), net in pad_net.items():
            self.net_parts.setdefault(net, set()).add(ref)
        self.mates = self.series_mates()

    def series_mates(self) -> dict[str, dict]:
        """Two-pin parts in series with the two lines of a differential pair (AC-coupling
        capacitors, damping resistors): ref -> {"mate": the other line's part, "pins": {my pin:
        mate's pin}}. They are placed side by side, pins level, so the pair stays coupled."""
        out = {}
        two = {r: [n for (r2, n) in self.pad_net if r2 == r] for r in self.parts}
        two = {r: pins for r, pins in two.items() if len(pins) == 2 and len(self.parts[r].geo[0][1]) == 2}
        for dp in self.plan.get("diff_pairs", []):
            side = {}
            for line, other in ((dp["p"], dp["n"]), (dp["n"], dp["p"])):
                for r, pins in two.items():
                    nets = [self.pad_net[(r, q)] for q in pins]
                    if line in nets and other not in nets:
                        far = nets[1 - nets.index(line)]
                        if far not in GROUND:
                            side.setdefault(line, []).append((r, pins, nets, far))
            for rp, pp, np_, fp_ in side.get(dp["p"], []):
                for rn, pn, nn, fn in side.get(dp["n"], []):
                    if rp in out or rn in out or fp_ == fn or _mate_key(fp_) != _mate_key(fn):
                        continue
                    a = {np_[i]: pp[i] for i in range(2)}
                    b = {nn[i]: pn[i] for i in range(2)}
                    out[rp] = {"mate": rn, "pins": {a[dp["p"]]: b[dp["n"]], a[fp_]: b[fn]}}
                    out[rn] = {"mate": rp, "pins": {v: k for k, v in out[rp]["pins"].items()}}
        return out

    def nets_of(self, ref: str) -> set[str]:
        return {n for (r, _p), n in self.pad_net.items() if r == ref}

    def commit(self, p: Part, x: float, y: float, rot: int) -> None:
        p.x, p.y, p.rot, p.placed = x, y, rot, True
        self.obstacles.append(p.box())

    def free(self, box, extra: list | None = None) -> bool:
        if not inside(box, self.area):
            return False
        return not any(overlaps(box, o) for o in self.obstacles + (extra or []))

    # fixed items -------------------------------------------------------------
    def place_holes(self, refs: list[str], inset: float) -> None:
        corners = [(self.x0 + inset, self.y0 + inset), (self.x0 + self.w - inset, self.y0 + inset),
                   (self.x0 + inset, self.y0 + self.h - inset), (self.x0 + self.w - inset, self.y0 + self.h - inset)]
        for ref, (x, y) in zip(refs, corners):
            p = self.parts[ref]
            p.x, p.y, p.rot, p.placed = x, y, 0, True
            self.obstacles.append(p.box())

    def place_fiducials(self, refs: list[str], inset: float = 3.0) -> None:
        """Three fiducials near three corners (top-left, top-right, bottom-left: not symmetric,
        so the machine sees which way round the board is), as close to the corner as is free."""
        corners = [(self.x0, self.y0, 1, 1), (self.x0 + self.w, self.y0, -1, 1), (self.x0, self.y0 + self.h, 1, -1)]
        for ref, (cx, cy, sx, sy) in zip(refs, corners):
            p = self.parts[ref]
            best = None
            for i in range(0, 60):
                for j in range(0, 60):
                    d = math.hypot(i, j)
                    if best is not None and d >= best[0]:
                        continue
                    x, y = cx + sx * (inset + i * 0.5), cy + sy * (inset + j * 0.5)
                    box = p.box(x, y, 0)
                    if self.free((box[0] - 0.5, box[1] - 0.5, box[2] + 0.5, box[3] + 0.5)):
                        best = (d, x, y)
            if best:
                self.commit(p, best[1], best[2], 0)

    def place_edge(self, ref: str, side: str = "top", along: float = 0.5) -> None:
        p = self.parts[ref]
        m = p.edge_marker()
        rot = {"top": 180, "bottom": 0, "left": 270, "right": 90}[side] if m is not None and m > 0 else \
            {"top": 0, "bottom": 180, "left": 90, "right": 270}[side]
        if m is None:                      # no edge mark: turn the mating face (away from the pins) out
            for r in (0, 90, 180, 270):
                box, pads = p.geo[r]
                if layout_check.mating_side(box, list(pads.values())) == side:
                    rot = r
                    break
        bx0, by0, bx1, by1 = p.outer[rot]           # flush with the courtyard or the silk, whichever is out
        bx0, by0, bx1, by1 = bx0 - 0.05, by0 - 0.05, bx1 + 0.05, by1 + 0.05
        cx = self.x0 + self.w * along
        cy = self.y0 + self.h * along
        if m is not None:
            off = abs(m)
            pos = {"top": (cx, self.y0 + off), "bottom": (cx, self.y0 + self.h - off),
                   "left": (self.x0 + off, cy), "right": (self.x0 + self.w - off, cy)}[side]
        else:
            pos = {"top": (cx, self.y0 - by0), "bottom": (cx, self.y0 + self.h - by1),
                   "left": (self.x0 - bx0, cy), "right": (self.x0 + self.w - bx1, cy)}[side]
        # slide along the edge until it clears the mounting holes
        for step in range(0, 200):
            for sgn in (1, -1):
                dx = sgn * step * GRID if side in ("top", "bottom") else 0
                dy = sgn * step * GRID if side in ("left", "right") else 0
                x, y = pos[0] + dx, pos[1] + dy
                box = p.box(x, y, rot)
                if not any(overlaps(box, o) for o in self.obstacles):
                    p.x, p.y, p.rot, p.placed = x, y, rot, True
                    self.obstacles.append(box)
                    return
        raise SystemExit(f"no room for {ref} on the {side} edge")

    # clusters ----------------------------------------------------------------
    def best_spot(self, p: Part, targets: list[tuple[tuple[float, float], str]], near: tuple[float, float],
                  local: list | None, use_area: bool, radius: float = 18.0, pair_ends: list | None = None,
                  room: tuple | None = None, lane_refs: list | None = None, twin: tuple | None = None,
                  extra: list | None = None):
        """Best (x, y, rot) for p: its pads on each target net close to the target points.
        pair_ends: [((anchor P pad xy, anchor N pad xy), (my P pad, my N pad))] to keep in order.
        room: (anchor box, mm): keep that much space from the anchor for the pairs between them.
        twin: (Part, {my pin: its pin}): the other line's series part, placed beside p, pins level;
        the result then carries its (x, y, rot) as a fifth item."""
        best = None
        lanes = self.pair_lanes(lane_refs) if p.n_pads <= 3 else []
        my_nets = {self.pad_net.get((p.ref, q)) for q in p.geo[0][1]}
        # only a pair's series parts sit in its lane; terminations and stubs go beside it
        lanes = [ln for ln, nets in lanes if not (p.ref in self.mates and my_nets & nets)]
        # a decoupling capacitor only stays off other pins' centre lines (their tracks can leave
        # at 45 degrees past it); any other small part keeps their whole straight exit free
        decap = p.ref.startswith("C") and p.n_pads == 2 and bool(my_nets & GROUND)
        escapes = self.escape_bands(my_nets, lane_refs, narrow=decap) if p.n_pads <= 3 and self.crowded else []
        rots = (0, 90, 180, 270)
        step = GRID
        n = int(radius / step)
        cands = sorted(((i * step, j * step) for i in range(-n, n + 1) for j in range(-n, n + 1)),
                       key=lambda d: d[0] * d[0] + d[1] * d[1])
        # exact spots (a decoupling capacitor straight out from its pin) before the grid
        cands = [(ex - near[0], ey - near[1], True) for ex, ey in (extra or [])] + [(dx, dy, False) for dx, dy in cands]
        for dx, dy, exact in cands:
            dist0 = math.hypot(dx, dy)
            if not exact and best is not None and dist0 > best[0] + 6:
                break
            x, y = near[0] + dx, near[1] + dy
            for rot in rots:
                box = p.box(x, y, rot)
                if use_area:
                    if not self.free(box, local):
                        continue
                elif any(overlaps(box, o) for o in (local or [])):
                    continue
                cost = 0.0
                for t in targets:
                    (tx, ty), num = t[0], t[1]
                    px, py = p.pad(num, x, y, rot)
                    cost += (t[2] if len(t) > 2 else 1.0) * math.hypot(px - tx, py - ty)
                cost += 0.05 * (rot % 180 != 0)
                if lanes:            # keep out of the lanes where other pairs leave an IC
                    cost += LANE_COST * sum(1 for ln in lanes if overlaps(_copper(box), ln, 0.0))
                if escapes:          # and off the straight way out of other nets' fine-pitch pins
                    cb = p.copper(x, y, rot)
                    cost += LANE_COST * sum(1 for whole, bands in escapes if overlaps(cb, whole, 0.0)
                                            for bd in bands if overlaps(cb, bd, 0.0))
                if room:             # a channel for the pairs and their series parts
                    ab = room[0]
                    gap = max(ab[0] - box[2], box[0] - ab[2], ab[1] - box[3], box[1] - ab[3])
                    cost += 8.0 * max(0.0, room[1] - gap)
                if pair_ends:        # keep a differential pair's order (no crossing between the ends)
                    for (ap, an, ac), (pp, pn) in pair_ends:
                        if pair_flips((ap, an), ac, (p.pad(pp, x, y, rot), p.pad(pn, x, y, rot)), p.center(x, y, rot)):
                            cost += 15.0
                tw = None
                if twin:
                    tw = self._twin_spot(p, x, y, rot, twin, local, use_area, lanes)
                    if tw is None:
                        continue
                    cost += tw[0]
                if best is None or cost < best[0]:
                    best = (cost, x, y, rot) + ((tw[1:],) if tw else ())
        return best

    def _twin_spot(self, p: Part, x: float, y: float, rot: int, twin: tuple, local, use_area: bool, lanes):
        """Where the other line's series part goes beside p at (x, y, rot): (cost, x, y, rot)."""
        q, pins = twin
        (m1, t1), (m2, t2) = list(pins.items())
        a, b = p.pad(m1, x, y, rot), p.pad(m2, x, y, rot)
        L = math.hypot(b[0] - a[0], b[1] - a[1]) or 1.0
        nx, ny = -(b[1] - a[1]) / L, (b[0] - a[0]) / L
        bx = p.box(x, y, rot)
        best = None
        for qrot in (rot, (rot + 180) % 360):
            for sgn in (1, -1):
                for extra in (0.0, 0.25, 0.5):
                    # level: the twin's pins straight across from p's matching pins
                    d = abs((bx[2] - bx[0]) * nx) + abs((bx[3] - bx[1]) * ny) + SPACING + extra
                    cx, cy = x + sgn * nx * d, y + sgn * ny * d
                    qa, qb = q.pad(t1, cx, cy, qrot), q.pad(t2, cx, cy, qrot)
                    ea = (a[0] + sgn * nx * d, a[1] + sgn * ny * d)
                    if math.hypot(qa[0] - ea[0], qa[1] - ea[1]) > 0.3:
                        continue
                    box = q.box(cx, cy, qrot)
                    if overlaps(box, bx, SPACING - 0.01):
                        continue
                    if use_area and not self.free(box, local):
                        continue
                    if not use_area and any(overlaps(box, o) for o in (local or [])):
                        continue
                    c = extra + LANE_COST * sum(1 for ln in lanes if overlaps(_copper(box), ln, 0.0))
                    if best is None or c < best[0]:
                        best = (c, cx, cy, qrot)
                    break
        return best

    def cluster(self, block_refs: list[str]) -> None:
        refs = sorted(block_refs, key=lambda r: -self.parts[r].n_pads)
        placed_in_block = [r for r in refs if self.parts[r].placed]
        anchor = placed_in_block[0] if placed_in_block else refs[0]
        a = self.parts[anchor]
        absolute = a.placed
        if not absolute:
            a.x, a.y, a.rot = 0.0, 0.0, 0
        local_boxes = [] if absolute else [a.box()]
        members = [anchor]
        assigned: dict[str, int] = {}
        a_nets = {}
        for num in a.geo[a.rot][1]:
            net = self.pad_net.get((anchor, num))
            if net:
                a_nets.setdefault(net, []).append(num)
        rest = [r for r in refs if r != anchor and not self.parts[r].placed]

        supply = set(self.plan.get("supply_pins", {}).get(anchor, []))
        pair_nets = {n for dp in self.plan.get("diff_pairs", []) for n in (dp["p"], dp["n"])}
        supply_nets = {self.pad_net.get((anchor, q)) for q in supply} - {None}

        def link(r):
            # placement order = priority for the best spots: small decoupling capacitors on the
            # anchor's supply pins (a switching regulator's input capacitors among them) first,
            # then the inductor on its switch node, then bulk capacitors, then the rest
            nets = self.nets_of(r)
            shared = (nets & set(a_nets)) - GROUND
            two = len(self.parts[r].geo[0][1]) == 2
            f = self.farads.get(r, 0.0)
            if r.startswith("C") and two and nets & GROUND and not shared & supply_nets:
                owner = next((m for m in rest if any(self.pad_net.get((m, q)) in nets - GROUND
                                                     for q in self.plan.get("supply_pins", {}).get(m, []))), None)
                if owner:          # right after the IC whose supply it decouples
                    o_shared = (self.nets_of(owner) & set(a_nets)) - GROUND
                    return (4, -len(o_shared), -self.parts[owner].n_pads + 0.5, f + 0.0, r)
            if r.startswith("C") and two and nets & GROUND and shared & supply_nets:
                return (0 if f <= 1.0e-6 or a.block.startswith("buck_") else 3, f, 0, 0.0, r)
            if r.startswith("L") and any(n.split("/")[-1].startswith("SW_") for n in shared):
                return (1, 0.0, 0, 0.0, r)
            if r.startswith("R") and any(n.split("/")[-1].startswith("FB_") for n in shared):
                return (2, 0.0, 0, 0.0, r)
            return (4, -len(shared), -self.parts[r].n_pads, 0.0, r)
        for r in sorted(rest, key=link):
            if r in members:                # placed already as a series twin
                continue
            p = self.parts[r]
            targets = []
            for num in p.geo[0][1]:
                net = self.pad_net.get((r, num))
                if net is None:
                    continue
                decap = r.startswith("C") and len(p.geo[0][1]) == 2 and self.nets_of(r) & GROUND
                # a decoupling capacitor serves an IC's supply pin: if the anchor has this net on
                # no supply pin (a connector's LED or centre-tap feed), it goes to the IC that does
                ic_owner = decap and net not in GROUND and not any(q in supply for q in a_nets.get(net, [])) and any(
                    m != anchor and any(self.pad_net.get((m, q)) == net for q in self.plan.get("supply_pins", {}).get(m, []))
                    for m in members)
                if net in a_nets and net not in GROUND and not ic_owner:
                    pads = a_nets[net]
                    if decap and any(q in supply for q in pads):
                        pads = [q for q in pads if q in supply]      # at a supply pin, not EN/sense
                    apad = min(pads, key=lambda q: assigned.get(q, 0))
                    assigned[apad] = assigned.get(apad, 0) + 1
                    bn = net.split("/")[-1]
                    weight = 3.0 if bn.startswith(("SW_", "FB_")) else 2.0 if decap else 1.0
                    targets.append((a.pad(apad), num, weight))
                    # a part on a differential pair (ESD, termination) also goes towards the
                    # block's other end of the pair, so it sits in the line of flow
                    if net in pair_nets:
                        for m in members[1:]:
                            mq = next((q for q in self.parts[m].geo[self.parts[m].rot][1]
                                       if self.pad_net.get((m, q)) == net), None)
                            if mq is not None:
                                targets.append((self.parts[m].pad(mq), num, 1.0))
                                break
                    # a two-pin part between this pin and ground (decoupling): its ground pad
                    # goes to the anchor's nearest ground pin
                    if len(p.geo[0][1]) == 2:
                        other = next(q for q in p.geo[0][1] if q != num)
                        gnet = self.pad_net.get((r, other))
                        if gnet in GROUND and gnet in a_nets:
                            sx, sy = a.pad(apad)
                            g = min(a_nets[gnet], key=lambda q: math.hypot(a.pad(q)[0] - sx, a.pad(q)[1] - sy))
                            if math.hypot(a.pad(g)[0] - sx, a.pad(g)[1] - sy) < 4.0:
                                targets.append((a.pad(g), other, 1.0))
                else:  # nets to other members of the block
                    others = [m for m in members if m != anchor and any(
                        self.pad_net.get((m, q)) == net for q in self.parts[m].geo[self.parts[m].rot][1])]
                    decap = r.startswith("C") and len(p.geo[0][1]) == 2 and self.nets_of(r) & GROUND
                    # a decoupling capacitor goes to the supply pin of the IC that owns this rail
                    owner = next((m for m in others if any(
                        self.pad_net.get((m, q)) == net for q in self.plan.get("supply_pins", {}).get(m, []))), None)
                    if decap and owner and net not in GROUND:
                        m = self.parts[owner]
                        sp = [q for q in self.plan["supply_pins"][owner] if self.pad_net.get((owner, q)) == net]
                        q = min(sp, key=lambda q: assigned.get((owner, q), 0))
                        assigned[(owner, q)] = assigned.get((owner, q), 0) + 1
                        targets.append((m.pad(q), num, 2.0))
                        other = next(o for o in p.geo[0][1] if o != num)
                        gq = [g for g in m.geo[m.rot][1] if self.pad_net.get((owner, g)) in GROUND]
                        if gq:
                            sx, sy = m.pad(q)
                            g = min(gq, key=lambda g: math.hypot(m.pad(g)[0] - sx, m.pad(g)[1] - sy))
                            if math.hypot(m.pad(g)[0] - sx, m.pad(g)[1] - sy) < 4.0:
                                targets.append((m.pad(g), other, 1.0))
                    elif others and net not in GROUND:
                        # crowded placement: a part shared by an IC and a small part (a crystal's
                        # load capacitor) sits at the small part, out of the IC's pin row
                        who = min(others, key=lambda o: self.parts[o].n_pads) if self.crowded else others[0]
                        m = self.parts[who]
                        q = next(q for q in m.geo[m.rot][1] if self.pad_net.get((who, q)) == net)
                        targets.append((m.pad(q), num))
            # a plane net is reached through the part's own via: only a decoupling capacitor is
            # pulled to an IC's pin on it, a pull-up goes by its signal end alone
            planes = set((self.plan.get("planes") or {}).values())
            decap2 = r.startswith("C") and len(p.geo[0][1]) == 2 and self.nets_of(r) & GROUND
            if self.crowded and planes and not decap2:
                sig = [t for t in targets if self.pad_net.get((r, t[1])) not in planes]
                if sig:
                    targets = sig
            mate = self.mates.get(r)
            if mate and mate["mate"] in members:
                # the other line's series part is down already: sit beside it, pin level with pin
                m = self.parts[mate["mate"]]
                targets = [(m.pad(mq), mine, 4.0) for mine, mq in mate["pins"].items()] + \
                          [(t[0], t[1], 0.5) for t in targets]
            if not targets:
                targets = [((a.x, a.y), next(iter(p.geo[0][1])))]
            near = (sum(t[0][0] for t in targets) / len(targets), sum(t[0][1] for t in targets) / len(targets))
            ends = []
            for dp in self.plan.get("diff_pairs", []):
                mine = {self.pad_net.get((r, q)): q for q in p.geo[0][1]}
                if dp["p"] in mine and dp["n"] in mine and dp["p"] in a_nets and dp["n"] in a_nets \
                        and r.startswith("U"):
                    ap, an = self.pair_pads(anchor, dp, near)
                    ends.append(((a.pad(ap), a.pad(an), a.center()), (mine[dp["p"]], mine[dp["n"]])))
            # a crystal keeps its two pins in the order of the IC pins they connect to: crossed,
            # one line has to cut through the other's way out of the fine-pitch pin row
            if r.startswith("Y") and p.n_pads <= 4:
                sig = [(self.pad_net.get((r, q)), q) for q in p.geo[0][1]
                       if self.pad_net.get((r, q)) and self.pad_net.get((r, q)) not in GROUND]
                if len(sig) == 2:
                    for m in members:
                        mq = {self.pad_net.get((m, q)): q for q in self.parts[m].geo[self.parts[m].rot][1]}
                        if sig[0][0] in mq and sig[1][0] in mq and self.parts[m].n_pads >= 8:
                            mp = self.parts[m]
                            ends.append(((mp.pad(mq[sig[0][0]]), mp.pad(mq[sig[1][0]]), mp.center()),
                                         (sig[0][1], sig[1][1])))
            room = None
            if ends:
                # pairs from this part to the anchor (a connector): their width plus room for
                # series and termination parts, so they can run coupled and be length matched
                mine = {self.pad_net.get((r, q)) for q in p.geo[0][1]}
                prs = [dp for dp in self.plan.get("diff_pairs", []) if dp["p"] in mine and dp["n"] in mine]
                need = sum(2 * dp.get("w", 0.2) + dp.get("gap", 0.2) + 0.4 for dp in prs)
                if len(prs) > 1:
                    # the channel also holds what stands in it: a series part on the pairs and a
                    # decoupling capacitor in front of the IC's supply pins, each with spacing
                    two_pin = [max(q.box(0, 0, 0)[2] - q.box(0, 0, 0)[0], q.box(0, 0, 0)[3] - q.box(0, 0, 0)[1])
                               for q2 in block_refs for q in [self.parts[q2]] if len(q.geo[0][1]) == 2]
                    part = max(two_pin, default=1.0)
                    room = (a.box(), need + max(1.5, 2 * (part + SPACING)))
            twin = None
            if mate and mate["mate"] not in members and mate["mate"] in rest:
                twin = (self.parts[mate["mate"]], mate["pins"])
            extra = self.pin_spots(p, targets, members) if r.startswith("C") and len(p.geo[0][1]) == 2 else None
            spot = self.best_spot(p, targets, near, local_boxes, use_area=absolute, pair_ends=ends, room=room,
                                  lane_refs=members, twin=twin, extra=extra)
            if spot is None:
                spot = self.best_spot(p, targets, near, local_boxes, use_area=absolute, radius=40, pair_ends=ends,
                                      room=room, lane_refs=members, twin=twin)
            if spot is None:
                raise SystemExit(f"no room for {r} near {anchor}")
            _c, x, y, rot = spot[:4]
            p.x, p.y, p.rot = x, y, rot
            if absolute:
                self.commit(p, x, y, rot)
            else:
                local_boxes.append(p.box())
            members.append(r)
            if len(spot) > 4:               # the other line's series part, beside it
                q = self.parts[mate["mate"]]
                q.x, q.y, q.rot = spot[4]
                if absolute:
                    self.commit(q, q.x, q.y, q.rot)
                else:
                    local_boxes.append(q.box())
                members.append(mate["mate"])
        if absolute:
            return
        # place the whole cluster on the board; if it does not fit as one group, place the
        # anchor alone and then its parts one by one around it in the space that is left
        if self.drop_cluster(members, CLUSTER_GAP) or self.drop_cluster(members, SPACING):
            return
        for r in members[1:]:
            q = self.parts[r]
            q.x, q.y, q.rot = 0.0, 0.0, 0
        if not self.drop_cluster([anchor], SPACING):
            raise SystemExit(f"no room for {anchor} ({a.box()[2] - a.box()[0]:.1f} x "
                             f"{a.box()[3] - a.box()[1]:.1f} mm); make the board larger")
        self.cluster(block_refs)

    def pin_spots(self, p: Part, targets: list, members: list[str]) -> list[tuple[float, float]]:
        """Centres for a decoupling capacitor straight out from the supply pin it serves (its
        heaviest target), just clear of the IC's courtyard, slid sideways in 0.05 mm steps: fine
        enough to fit between two pair lanes, which the placement grid would step over."""
        heavy = [t for t in targets if len(t) > 2 and t[2] >= 2.0]
        if not heavy:
            return []
        (tx, ty), _num, _w = heavy[0][:3]
        ic = next((self.parts[m] for m in members if self.parts[m].n_pads > 3 and any(
            abs(self.parts[m].pad(q)[0] - tx) < 1e-6 and abs(self.parts[m].pad(q)[1] - ty) < 1e-6
            for q in self.parts[m].geo[self.parts[m].rot][1])), None)
        if ic is None:
            return []
        bx = ic.box()
        cx, cy = ic.center()
        out = []
        dims = {(round(b[2] - b[0], 3), round(b[3] - b[1], 3)) for b in (p.box(0, 0, rot) for rot in (0, 90))}
        horizontal = abs(tx - cx) * (bx[3] - bx[1]) >= abs(ty - cy) * (bx[2] - bx[0])
        gap = SPACING + 0.02             # a hair over the spacing: overlaps() refuses exact equality
        for w, h in dims:
            for k in range(-12, 13):
                off = 0.05 * k
                if horizontal:
                    x = bx[0] - gap - w / 2 if tx < cx else bx[2] + gap + w / 2
                    out.append((x, ty + off))
                else:
                    y = bx[1] - gap - h / 2 if ty < cy else bx[3] + gap + h / 2
                    out.append((tx + off, y))
        return out

    def pair_lanes(self, also: list | None = None) -> list[tuple[tuple, set[str]]]:
        """Where differential pairs leave the placed ICs: (the strip in front of each pair's two
        pins, out to LANE_MM from the courtyard; the pair's nets)."""
        out = []
        for dp in self.plan.get("diff_pairs", []):
            for ref in self.net_parts.get(dp["p"], set()) & self.net_parts.get(dp["n"], set()):
                q = self.parts[ref]
                if not (q.placed or ref in (also or [])) or not ref.startswith("U"):
                    continue
                pins = [num for num in q.geo[q.rot][1] if self.pad_net.get((ref, num)) in (dp["p"], dp["n"])]
                pts = [q.pad(num) for num in pins]
                bx = q.box()
                xs, ys = [t[0] for t in pts], [t[1] for t in pts]
                # beside the outer pins: the pair's own copper and its clearance, no more (a
                # decoupling capacitor for a supply pin between two pairs must still fit)
                m = dp.get("w", 0.2) / 2 + float(self.plan.get("rules", {}).get("clearance", 0.15))
                side = min((min(xs) - bx[0], "l"), (bx[2] - max(xs), "r"), (min(ys) - bx[1], "t"),
                           (bx[3] - max(ys), "b"))[1]          # the courtyard side the pins are on
                lane = {"l": (bx[0] - LANE_MM, min(ys) - m, min(xs), max(ys) + m),
                        "r": (max(xs), min(ys) - m, bx[2] + LANE_MM, max(ys) + m),
                        "t": (min(xs) - m, bx[1] - LANE_MM, max(xs) + m, min(ys)),
                        "b": (min(xs) - m, max(ys), max(xs) + m, bx[3] + LANE_MM)}[side]
                out.append((self._channel(ref, dp, lane, also or []), {dp["p"], dp["n"]}))
        return out

    def escape_bands(self, mine: set, also: list | None = None,
                     narrow: bool = False) -> list[tuple[tuple, list[tuple]]]:
        """The straight way out of each pin of the placed fine-pitch ICs whose net is not one of
        mine: [(all bands of an IC, [band per pin])], each band from the pad tip ESCAPE_PLACE_MM
        out, as wide as a track and its clearance on each side of the pin's centre line (narrow:
        ALIGN_SLACK_MM less, so a 0402 aligned with its own pin still fits at 0.5 mm pitch)."""
        rules = self.plan.get("rules", {})
        clr = float(rules.get("clearance", 0.15))
        half = float(rules.get("track", 0.2)) / 2 + (clr - ALIGN_SLACK_MM if narrow else clr)
        out = []
        for ref, q in self.parts.items():
            if not (q.placed or ref in (also or [])) or q.n_pads < 8:
                continue
            pads, ext = q.geo[q.rot][1], q.pext[q.rot]
            pts = list(pads.items())
            bands = []
            for num, (px, py) in pts:
                net = self.pad_net.get((ref, num))
                hw, hh = ext.get(num, (0.0, 0.0))
                if not net or net in mine or net in GROUND or abs(hw - hh) < 1e-3:
                    continue
                near = min((math.hypot(px - ox, py - oy) for n2, (ox, oy) in pts if n2 != num), default=9.0)
                if near > FINE_PITCH:
                    continue
                x, y = q.pad(num)
                cx, cy = q.center()
                if hw > hh:                          # the pin points left or right
                    sgn = 1.0 if x > cx else -1.0
                    a, b = x + sgn * hw, x + sgn * (hw + ESCAPE_PLACE_MM)
                    bands.append((min(a, b), y - half, max(a, b), y + half))
                else:
                    sgn = 1.0 if y > cy else -1.0
                    a, b = y + sgn * hh, y + sgn * (hh + ESCAPE_PLACE_MM)
                    bands.append((x - half, min(a, b), x + half, max(a, b)))
            if bands:
                whole = (min(t[0] for t in bands), min(t[1] for t in bands),
                         max(t[2] for t in bands), max(t[3] for t in bands))
                out.append((whole, bands))
        return out

    def _channel(self, ref: str, dp: dict, lane: tuple, block: list) -> tuple:
        """An IC that runs several pairs to a connector of its own block (PHY to jack): each
        pair's lane reaches all the way to the connector's pins, so only the pairs' series parts
        stand between them and terminations, LED resistors and pull-ups go beside the pairs."""
        if ref not in block:
            return lane
        for c in self.net_parts.get(dp["p"], set()) & self.net_parts.get(dp["n"], set()):
            if not c.startswith("J") or c not in block:
                continue
            shared = sum(1 for d2 in self.plan.get("diff_pairs", [])
                         if {ref, c} <= self.net_parts.get(d2["p"], set()) & self.net_parts.get(d2["n"], set()))
            if shared < 2:
                continue
            cq = self.parts[c]
            pts = [cq.pad(num) for num in cq.geo[cq.rot][1] if self.pad_net.get((c, num)) in (dp["p"], dp["n"])]
            if pts:
                lane = (min(lane[0], *(t[0] for t in pts)), min(lane[1], *(t[1] for t in pts)),
                        max(lane[2], *(t[0] for t in pts)), max(lane[3], *(t[1] for t in pts)))
        return lane

    def _turn(self, members: list[str], k: int) -> dict[str, tuple[float, float, int]]:
        """Member positions with the whole group turned by k degrees (KiCad's sense) about 0,0."""
        if k == 0:
            return {r: (self.parts[r].x, self.parts[r].y, self.parts[r].rot) for r in members}
        c, s_ = round(math.cos(math.radians(k))), round(math.sin(math.radians(k)))
        sgn = 1
        for r in members:                       # the sense KiCad rotates pads in, from a part's pads
            g0, gk = self.parts[r].geo[0][1], self.parts[r].geo[k][1]
            far = [q for q in g0 if abs(g0[q][0]) + abs(g0[q][1]) > 0.3]
            if far:
                x, y = g0[far[0]]
                sgn = 1 if abs(gk[far[0]][0] - (x * c + y * s_)) + abs(gk[far[0]][1] - (-x * s_ + y * c)) < 0.01 else -1
                break
        out = {}
        for r in members:
            p = self.parts[r]
            out[r] = (p.x * c + sgn * p.y * s_, -sgn * p.x * s_ + p.y * c, (p.rot + k) % 360)
        return out

    def pair_pads(self, ref: str, dp: dict, toward, pos=None):
        """The part's P and N pads nearest a point (a pass-through ESD part has two of each)."""
        part = self.parts[ref]
        x, y, rot = pos if pos else (part.x, part.y, part.rot)
        res = []
        for net in (dp["p"], dp["n"]):
            qs = [q for q in part.geo[0][1] if self.pad_net.get((ref, q)) == net]
            res.append(min(qs, key=lambda q: math.hypot(part.pad(q, x, y, rot)[0] - toward[0],
                                                       part.pad(q, x, y, rot)[1] - toward[1])))
        return res

    def _pair_cross(self, pos: dict[str, tuple[float, float, int]]) -> int:
        """Differential pairs whose order flips between a moved part and a placed one."""
        n = 0
        for dp in self.plan.get("diff_pairs", []):
            def has(r):
                nets = {self.pad_net.get((r, q)) for q in self.parts[r].geo[0][1]}
                return r[0] in "UJ" and dp["p"] in nets and dp["n"] in nets
            fixed = [o for o, q in self.parts.items() if q.placed and o not in pos and has(o)]
            for r, (x, y, rot) in pos.items():
                if not has(r):
                    continue
                # its neighbour in the chain: the nearest placed part on the pair
                for o in sorted(fixed, key=lambda o: math.hypot(self.parts[o].x - x, self.parts[o].y - y))[:1]:
                    po = self.parts[o]
                    mp, mn = self.pair_pads(r, dp, (po.x, po.y), (x, y, rot))
                    op, on = self.pair_pads(o, dp, (x, y))
                    if pair_flips((po.pad(op), po.pad(on)), po.center(),
                                  (self.parts[r].pad(mp, x, y, rot), self.parts[r].pad(mn, x, y, rot)),
                                  self.parts[r].center(x, y, rot)):
                        n += 1
        return n

    def drop_cluster(self, members: list[str], gap: float = CLUSTER_GAP) -> bool:
        """Put a placed-relative group on the board: the spot (and quarter turn of the whole group)
        nearest the parts it connects to, keeping differential pairs from crossing."""
        mine = set(members)
        links: list[tuple[float, float, float]] = []   # x, y, weight of placed parts connected
        for r in members:
            for net in self.nets_of(r) - GROUND:
                for other in self.net_parts.get(net, ()):
                    o = self.parts[other]
                    if other not in mine and o.placed:
                        links.append((o.x, o.y, 1.0 / max(1, len(self.net_parts[net]) - 1)))
        hot = [self.parts[r] for r in self.plan.get("hot_parts", []) if self.parts[r].placed]
        sensitive = any(r in self.plan.get("thermal_sensitive", []) for r in members)
        best = None
        step = 0.5
        turns = (0, 90, 180, 270) if links else (0,)
        for k in turns:
            pos = self._turn(members, k)
            boxes = [self.parts[r].box(*pos[r]) for r in members]
            bx0 = min(b[0] for b in boxes)
            by0 = min(b[1] for b in boxes)
            bx1 = max(b[2] for b in boxes)
            by1 = max(b[3] for b in boxes)
            ys = [self.area[1] - by0 + i * step for i in range(int((self.area[3] - self.area[1] - (by1 - by0)) / step) + 1)]
            xs = [self.area[0] - bx0 + i * step for i in range(int((self.area[2] - self.area[0] - (bx1 - bx0)) / step) + 1)]
            cx_mid, cy_mid = (bx0 + bx1) / 2, (by0 + by1) / 2
            for ox in xs:
                for oy in ys:
                    cx, cy = cx_mid + ox, cy_mid + oy
                    cost = sum(w * math.hypot(cx - lx, cy - ly) for lx, ly, w in links)
                    if not links:  # first cluster: centre of the board
                        cost = math.hypot(cx - (self.x0 + self.w / 2), cy - (self.y0 + self.h / 2))
                    cost += 0.5 * (k != 0)
                    if best is not None and cost >= best[0]:
                        continue            # the pair check below only adds cost
                    moved = [(b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy) for b in boxes]
                    if any(overlaps(m, o, gap) for m in moved for o in self.obstacles):
                        continue
                    if sensitive:
                        cost += sum(400.0 / max(1.0, math.hypot(cx - h.x, cy - h.y)) for h in hot)
                    cross = self._pair_cross({r: (x + ox, y + oy, rot) for r, (x, y, rot) in pos.items()})
                    cost += 25.0 * cross
                    if best is None or cost < best[0]:
                        best = (cost, ox, oy, pos)
        if best is None:
            return False
        _c, ox, oy, pos = best
        for r in members:
            x, y, rot = pos[r]
            self.commit(self.parts[r], x + ox, y + oy, rot)
        return True


# ----------------------------------------------------------------------------- board setup

def setup_board(board, plan: dict) -> None:
    b, rules = plan["board"], plan["rules"]
    board.SetCopperLayerCount(int(b.get("layers", 2)))
    ds = board.GetDesignSettings()
    ds.SetBoardThickness(MM(float(b.get("thickness", 1.6))))
    ds.m_CopperEdgeClearance = MM(float(b.get("edge_clearance", 0.5)))
    ds.m_TrackMinWidth = MM(rules["min_track"])
    ds.m_MinClearance = MM(rules["min_clearance"])
    vip = rules.get("via_in_pad")
    # with vias in BGA pads the board minimum is their size; a .kicad_dru rule keeps it under BGAs
    ds.m_ViasMinSize = MM(min(rules["min_via"], vip["via"]) if vip else rules["min_via"])
    ds.m_MinThroughDrill = MM(min(rules["min_drill"], vip["drill"]) if vip else rules["min_drill"])
    if vip and hasattr(ds, "m_ViasMinAnnularWidth"):
        ds.m_ViasMinAnnularWidth = min(ds.m_ViasMinAnnularWidth, MM((vip["via"] - vip["drill"]) / 2))
    ds.m_HoleClearance = MM(rules.get("hole_clearance", 0.25))
    ns = ds.m_NetSettings
    dflt = ns.GetDefaultNetclass()
    dflt.SetClearance(MM(rules["clearance"]))
    dflt.SetTrackWidth(MM(rules["track"]))
    dflt.SetViaDiameter(MM(rules["via_diameter"]))
    dflt.SetViaDrill(MM(rules["via_drill"]))
    for name, cls in rules.get("classes", {}).items():
        nc = pcbnew.NETCLASS(name)
        nc.SetClearance(MM(cls.get("clearance", rules["clearance"])))
        nc.SetTrackWidth(MM(cls["track"]))
        nc.SetViaDiameter(MM(cls.get("via_diameter", rules["via_diameter"])))
        nc.SetViaDrill(MM(cls.get("via_drill", rules["via_drill"])))
        if "diff_gap" in cls:
            nc.SetDiffPairWidth(MM(cls["track"]))
            nc.SetDiffPairGap(MM(cls["diff_gap"]))
        ns.SetNetclass(name, nc)
        for net in cls["nets"]:
            ns.SetNetclassPatternAssignment(net, name)


def outline(board, plan: dict) -> None:
    x0, y0 = 100.0, 100.0
    w, h = float(plan["board"]["width"]), float(plan["board"]["height"])
    pts = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
    for a, b in zip(pts, pts[1:] + pts[:1]):
        s = pcbnew.PCB_SHAPE(board, pcbnew.SHAPE_T_SEGMENT)
        s.SetStart(pcbnew.VECTOR2I(MM(a[0]), MM(a[1])))
        s.SetEnd(pcbnew.VECTOR2I(MM(b[0]), MM(b[1])))
        s.SetLayer(pcbnew.Edge_Cuts)
        s.SetWidth(MM(0.05))
        board.Add(s)


def add_zone(board, layer: int, net, plan: dict, priority: int = 0) -> None:
    x0, y0 = 100.0, 100.0
    w, h = float(plan["board"]["width"]), float(plan["board"]["height"])
    z = pcbnew.ZONE(board)
    z.SetLayer(layer)
    z.SetNet(net)
    z.SetAssignedPriority(priority)
    z.SetLocalClearance(MM(plan["rules"].get("zone_clearance", 0.25)))
    z.SetMinThickness(MM(plan["rules"].get("zone_min_width", 0.2)))
    z.SetPadConnection(pcbnew.ZONE_CONNECTION_THERMAL)
    z.SetThermalReliefGap(MM(0.3))
    z.SetThermalReliefSpokeWidth(MM(0.3))
    z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
    poly = z.Outline()
    poly.NewOutline()
    for x, y in [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]:
        poly.Append(MM(x), MM(y))
    board.Add(z)


# ----------------------------------------------------------------------------- plane fan-out

def _seg_point_dist(ax, ay, bx, by, px, py) -> float:
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(ax + t * dx - px, ay + t * dy - py)


def _seg_seg_dist(ax, ay, bx, by, cx, cy, dx, dy) -> float:
    """Distance between segments AB and CD (0 if they cross)."""
    def orient(px, py, qx, qy, rx, ry):
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)
    o1, o2 = orient(ax, ay, bx, by, cx, cy), orient(ax, ay, bx, by, dx, dy)
    o3, o4 = orient(cx, cy, dx, dy, ax, ay), orient(cx, cy, dx, dy, bx, by)
    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0) and o1 * o2 < 0 and o3 * o4 < 0:
        return 0.0
    return min(_seg_point_dist(ax, ay, bx, by, cx, cy), _seg_point_dist(ax, ay, bx, by, dx, dy),
               _seg_point_dist(cx, cy, dx, dy, ax, ay), _seg_point_dist(cx, cy, dx, dy, bx, by))


def _box_point_dist(b, px, py) -> float:
    dx = max(b[0] - px, 0.0, px - b[2])
    dy = max(b[1] - py, 0.0, py - b[3])
    return math.hypot(dx, dy)


def _box_seg_dist(b, ax, ay, bx, by) -> float:
    if _seg_point_dist(ax, ay, bx, by, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2) == 0:
        return 0.0
    n = max(2, int(math.hypot(bx - ax, by - ay) / 0.05))
    return min(_box_point_dist(b, ax + (bx - ax) * i / n, ay + (by - ay) * i / n) for i in range(n + 1))


def fanout(board, plan: dict, nets: dict, plane_nets: set[str]) -> dict:
    """Short track + via from every SMD pad on a plane net to its inner plane."""
    rules = plan["rules"]
    clr = rules["clearance"] + 0.02
    sizes = [(rules["via_diameter"], rules["via_drill"]), (max(rules["min_via"], 0.45), max(rules["min_drill"], 0.2))]
    x0, y0 = 100.0, 100.0
    w, h = float(plan["board"]["width"]), float(plan["board"]["height"])
    edge = float(plan["board"].get("edge_clearance", 0.5))
    pads = []
    for fp in board.GetFootprints():
        if hasattr(fp, "BuildCourtyardCaches"):
            fp.BuildCourtyardCaches()
        for pad in fp.Pads():
            bb = pad.GetBoundingBox()
            pads.append((pad, fp, (mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom()))))
    courtyards = {}
    for fp in board.GetFootprints():
        cy = fp.GetCourtyard(pcbnew.F_CrtYd)
        if cy.OutlineCount():
            bb = cy.BBox()
            courtyards[fp.GetReference()] = (mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom()))
    all_areas = [z for z in list(board.Zones()) + [z for fp in board.GetFootprints() for z in fp.Zones()]
                 if z.GetIsRuleArea()]
    areas = {"t": [z for z in all_areas if z.GetDoNotAllowTracks()],
             "v": [z for z in all_areas if z.GetDoNotAllowVias()]}

    def in_rule_area(x: float, y: float, margin: float = 0.0, kind: str = "t") -> bool:
        pt = pcbnew.VECTOR2I(MM(x), MM(y))
        m2 = MM(margin) ** 2
        return any(z.Outline().Contains(pt) or (m2 > 0 and z.Outline().SquaredDistance(pt) < m2)
                   for z in areas[kind])

    def seg_in_rule_area(ax, ay, bx, by, half_w: float = 0.0) -> bool:
        n = max(2, int(math.hypot(bx - ax, by - ay) / 0.05))
        return any(in_rule_area(ax + (bx - ax) * i / n, ay + (by - ay) * i / n, half_w + 0.02) for i in range(0, n + 1))

    vias: list[tuple[float, float, float, str]] = []      # x, y, radius, net
    # entries of `vias` that are samples of a track below the top layer: vias keep clear of
    # them, top-layer tracks do not need to (entry -> count, the same sample can occur twice)
    below: dict[tuple, int] = {}
    made: list[dict] = []
    joins: list[dict] = []
    segs_n: list[tuple[float, float, float, float, float, str]] = []
    segs: list[tuple[float, float, float, float, float]] = []   # ax, ay, bx, by, half width
    done, failed = 0, []

    def add_track(net: str, ax, ay, bx, by, tw):
        t = pcbnew.PCB_TRACK(board)
        t.SetStart(pcbnew.VECTOR2I(MM(ax), MM(ay)))
        t.SetEnd(pcbnew.VECTOR2I(MM(bx), MM(by)))
        t.SetWidth(MM(tw))
        t.SetLayer(pcbnew.F_Cu)
        t.SetNet(nets[net])
        t.SetLocked(True)
        board.Add(t)
        segs.append((ax, ay, bx, by, tw / 2))
        segs_n.append((ax, ay, bx, by, tw / 2, net))
        joins.append({"net": net, "a": [ax, ay], "b": [bx, by], "w": tw})
        return t

    bga_boxes: list[tuple] = []          # courtyards of BGAs (filled by the BGA pass below)

    def path_clear(net: str, pts, widths) -> bool:
        for (ax, ay), (bx, by), tw in zip(pts, pts[1:], widths):
            if seg_in_rule_area(ax, ay, bx, by, tw / 2):
                return False
            # the .kicad_dru rule: both items touching one BGA's courtyard -> the local clearance
            inside = [cy for cy in bga_boxes if _box_seg_dist(cy, ax, ay, bx, by) <= tw / 2]
            lc = max(BGA_CLEARANCE, rules["min_clearance"]) + 0.005

            def need(touches) -> float:
                return lc if inside and any(touches(cy) for cy in inside) else clr
            for o, ofp, ob in pads:
                if o.GetNetname() != net:
                    d = _pad_seg_dist(o, ob, ax, ay, bx, by)
                    if d < tw / 2 + clr and d < tw / 2 + need(lambda cy: _box_box_touch(cy, ob)):
                        return False
            for a_, b_, c_, d_, hw, n_ in segs_n:
                if n_ != net:
                    d = _seg_seg_dist(ax, ay, bx, by, a_, b_, c_, d_)
                    if d < hw + tw / 2 + clr and \
                            d < hw + tw / 2 + need(lambda cy: _box_seg_dist(cy, a_, b_, c_, d_) <= hw):
                        return False
            for v in vias:
                vx, vy, vr, n_ = v
                if n_ != net and v not in below:
                    d = _seg_point_dist(ax, ay, bx, by, vx, vy)
                    if d < vr + tw / 2 + clr and d < vr + tw / 2 + need(lambda cy: _box_point_dist(cy, vx, vy) <= vr):
                        return False
        return True

    # critical power paths first (buck switch node -> inductor): short, wide and direct, drawn
    # before any via so nothing can sit in their way
    pw = rules["classes"].get("Power", {}).get("track", rules["track"])
    for net in plan.get("critical_nets", []):
        members = [(pd, fp, pb) for pd, fp, pb in pads if pd.GetNetname() == net and pd.IsOnLayer(pcbnew.F_Cu)]
        by_fp: dict[str, list] = {}
        for m in members:
            by_fp.setdefault(m[1].GetReference(), []).append(m)
        if len(by_fp) < 2:
            continue
        ic_ref = max(by_fp, key=lambda r: (len(by_fp[r]), by_fp[r][0][1].Pads().__len__()))
        ic = sorted(by_fp[ic_ref], key=lambda m: (mm(m[0].GetPosition().x), mm(m[0].GetPosition().y)))
        short = min(min(pb[2] - pb[0], pb[3] - pb[1]) for _pd, _fp, pb in ic)
        for (p1, _f1, _b1), (p2, _f2, _b2) in zip(ic, ic[1:]):       # join the IC's pins of this net
            a = (mm(p1.GetPosition().x), mm(p1.GetPosition().y))
            b = (mm(p2.GetPosition().x), mm(p2.GetPosition().y))
            if math.hypot(b[0] - a[0], b[1] - a[1]) < 1.6 and path_clear(net, [a, b], [short]):
                add_track(net, a[0], a[1], b[0], b[1], short)
        fcx, fcy = mm(ic[0][1].GetPosition().x), mm(ic[0][1].GetPosition().y)
        for ref, tgt in by_fp.items():
            if ref == ic_ref:
                continue
            tpad, _tfp, tb = tgt[0]
            best = None
            for ipad, _ifp, ib in ic:
                px, py = mm(ipad.GetPosition().x), mm(ipad.GetPosition().y)
                dx, dy = px - fcx, py - fcy                  # out of the IC, along the pin
                if abs(dx) >= abs(dy):
                    ux, uy = (1.0 if dx > 0 else -1.0), 0.0
                    reach = (ib[2] - px if ux > 0 else px - ib[0])
                else:
                    ux, uy = 0.0, (1.0 if dy > 0 else -1.0)
                    reach = (ib[3] - py if uy > 0 else py - ib[1])
                for extra in (0.3, 0.6, 1.0):
                    ex, ey = px + ux * (reach + extra), py + uy * (reach + extra)
                    tx = min(max(ex, tb[0] + 0.2), tb[2] - 0.2)
                    ty = min(max(ey, tb[1] + 0.2), tb[3] - 0.2)
                    for pts in ([(px, py), (ex, ey), (tx, ty)], [(px, py), (ex, ey), (ex, ty), (tx, ty)],
                                [(px, py), (ex, ey), (tx, ey), (tx, ty)]):
                        pts = [q for i, q in enumerate(pts) if i == 0 or math.hypot(q[0] - pts[i - 1][0], q[1] - pts[i - 1][1]) > 1e-6]
                        widths = [short] + [pw] * (len(pts) - 2)
                        length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
                        if (best is None or length < best[0]) and path_clear(net, pts, widths):
                            best = (length, pts, widths)
            if best is None:
                continue
            _l, pts, widths = best
            centre = (mm(tpad.GetPosition().x), mm(tpad.GetPosition().y))
            if math.hypot(pts[-1][0] - centre[0], pts[-1][1] - centre[1]) > 1e-6:
                pts = pts + [centre]          # end at the pad centre: the router then sees the net as done
                widths = widths + [widths[-1]]
            for (ax, ay), (bx, by), tw in zip(pts, pts[1:], widths):
                add_track(net, ax, ay, bx, by, tw)

    # supply pins of fine-pitch ICs on a rail with no plane (a filtered analog supply): a short
    # stub straight out past the pin row first, so pair fan-outs and other tracks leave each its
    # exit and the routers start from open board, not from a pad boxed in by its neighbours
    supply_stubs = 0
    plane_or_gnd = set(plane_nets) | {plan.get("gnd_net", "GND")}
    for ref, pins in (plan.get("supply_pins") or {}).items():
        fp = board.FindFootprintByReference(ref)
        if fp is None:
            continue
        fpads = [q for q in fp.Pads() if q.GetAttribute() == pcbnew.PAD_ATTRIB_SMD]
        fcx, fcy = mm(fp.GetPosition().x), mm(fp.GetPosition().y)
        for pad in fpads:
            net = pad.GetNetname()
            if pad.GetNumber() not in pins or not net or net in plane_or_gnd:
                continue
            px, py = mm(pad.GetPosition().x), mm(pad.GetPosition().y)
            near = min((math.hypot(mm(q.GetPosition().x) - px, mm(q.GetPosition().y) - py)
                        for q in fpads if q is not pad), default=9.0)
            if near > FINE_PITCH:
                continue
            pb = _bbox_mm(pad)
            dx, dy = px - fcx, py - fcy
            if abs(dx) >= abs(dy):
                ux, uy, half = (1.0 if dx > 0 else -1.0), 0.0, (pb[2] - pb[0]) / 2
            else:
                ux, uy, half = 0.0, (1.0 if dy > 0 else -1.0), (pb[3] - pb[1]) / 2
            tw = max(rules["min_track"], min(rules["track"], min(pb[2] - pb[0], pb[3] - pb[1]) * 0.8))
            ex, ey = px + ux * (half + SUPPLY_STUB_MM), py + uy * (half + SUPPLY_STUB_MM)
            if not path_clear(net, [(px, py), (ex, ey)], [tw]):
                continue
            add_track(net, px, py, ex, ey, tw)
            supply_stubs += 1

    # crowded placement: every fine-pitch signal pin (not a pair's, the pair router takes those)
    # owns its way out of the pin row before any via or route can take it
    signal_stubs = 0
    if plan.get("placement") == "crowded":
        pair_nets = {n for dp in plan.get("diff_pairs", []) for n in (dp["p"], dp["n"])}
        for fp in board.GetFootprints():
            fpads = [q for q in fp.Pads() if q.GetAttribute() == pcbnew.PAD_ATTRIB_SMD]
            if len(fpads) < 8:
                continue
            fcx, fcy = mm(fp.GetPosition().x), mm(fp.GetPosition().y)
            supply = set((plan.get("supply_pins") or {}).get(fp.GetReference(), []))
            for pad in fpads:
                net = pad.GetNetname()
                if not net or net in plane_or_gnd or net in pair_nets or pad.GetNumber() in supply:
                    continue
                px, py = mm(pad.GetPosition().x), mm(pad.GetPosition().y)
                near = min((math.hypot(mm(q.GetPosition().x) - px, mm(q.GetPosition().y) - py)
                            for q in fpads if q is not pad), default=9.0)
                pb = _bbox_mm(pad)
                w_, h_ = pb[2] - pb[0], pb[3] - pb[1]
                if near > FINE_PITCH or abs(w_ - h_) < 1e-3:
                    continue
                if w_ > h_:
                    ux, uy, half = (1.0 if px > fcx else -1.0), 0.0, w_ / 2
                else:
                    ux, uy, half = 0.0, (1.0 if py > fcy else -1.0), h_ / 2
                tw = max(rules["min_track"], min(rules["track"], min(w_, h_) * 0.8))
                ex, ey = px + ux * (half + SUPPLY_STUB_MM), py + uy * (half + SUPPLY_STUB_MM)
                if path_clear(net, [(px, py), (ex, ey)], [tw]):
                    add_track(net, px, py, ex, ey, tw)
                    signal_stubs += 1

    # BGAs: every ball on a net gets a dog-bone, a short diagonal track to a via in the middle of
    # its four-ball square, pointing away from the package centre; plane balls reach the planes
    # through it, signal balls the bottom layer (the outer ring's signals escape on top instead)
    bga_done: set[str] = set()
    bga_report: dict[str, dict] = {}
    bga_info: dict[str, dict] = {}       # ref -> pitch, courtyard, ball-centre extent (for the pair router)
    pair_nets = {n for dp in plan.get("diff_pairs", []) or [] for n in (dp.get("p"), dp.get("n")) if n}
    bga_deferred: list = []              # pair balls one row in: the pair router escapes them on top

    def add_via(net, vx, vy, vd_, vdr_):
        v = pcbnew.PCB_VIA(board)
        v.SetPosition(pcbnew.VECTOR2I(MM(vx), MM(vy)))
        v.SetWidth(MM(vd_))
        v.SetDrill(MM(vdr_))
        v.SetNet(nets[net])
        v.SetLocked(True)
        board.Add(v)
        vias.append((vx, vy, vd_ / 2, net))

    def via_in_ball(pad, g):
        """A filled, capped via in the ball's own pad (fine pitch: no room between the balls)."""
        vip = g["vip"]
        net = pad.GetNetname()
        px, py = mm(pad.GetPosition().x), mm(pad.GetPosition().y)
        r_, lclr_ = vip["via"] / 2, g["lclr"]
        if any(o is not pad and o.GetNetname() != net and _pad_point_dist(o, ob, px, py) < r_ + lclr_
               for o, ofp, ob in pads):
            return False
        if any(math.hypot(px - ax, py - ay) < r_ + ar + lclr_ for ax, ay, ar, _n in vias):
            return False
        if any(n_ != net and _seg_point_dist(a_, b_, c_, d_, px, py) < r_ + hw + lclr_
               for a_, b_, c_, d_, hw, n_ in segs_n):
            return False
        add_via(net, px, py, vip["via"], vip["drill"])
        made.append({"net": net, "a": [px, py], "b": [px, py], "w": 0, "via": [vip["via"], vip["drill"]],
                     "pad": f"{g['ref']}-{pad.GetNumber()}", "bga": True, "via_in_pad": True, "alone": True})
        bga_done.add(f"{g['ref']}-{pad.GetNumber()}")
        g["rep"]["via_in_pad"] = g["rep"].get("via_in_pad", 0) + 1
        return True

    def dogbone(pad, g):
        """A dog-bone for one ball: a short diagonal track to a via in its four-ball square; at a
        pitch too fine for that (or no room), a via in the pad when the fab offers it."""
        if g["vip"] and g["pitch"] < VIP_PITCH - 1e-6 and via_in_ball(pad, g):
            return True
        net = pad.GetNetname()
        px, py = mm(pad.GetPosition().x), mm(pad.GetPosition().y)
        pitch_, bcx_, bcy_, vd_, vdr_, lclr_, twb_ = (g[k] for k in ("pitch", "cx", "cy", "vd", "vdr", "lclr", "tw"))
        r_ = vd_ / 2
        sx = 1.0 if px >= bcx_ else -1.0
        sy = 1.0 if py >= bcy_ else -1.0
        for dx, dy in ((sx, sy), (sx, -sy), (-sx, sy), (-sx, -sy)):
            vx, vy = px + dx * pitch_ / 2, py + dy * pitch_ / 2
            if not (x0 + edge + r_ <= vx <= x0 + w - edge - r_ and y0 + edge + r_ <= vy <= y0 + h - edge - r_):
                continue
            if any(o.GetNetname() != net and _pad_point_dist(o, ob, vx, vy) < r_ + lclr_ for o, ofp, ob in pads
                   if o is not pad):
                continue
            if any(o is not pad and o.GetNetname() != net and _pad_seg_dist(o, ob, px, py, vx, vy) < twb_ / 2 + lclr_
                   for o, ofp, ob in pads):
                continue
            if any(math.hypot(vx - ax, vy - ay) < r_ + ar + lclr_ for ax, ay, ar, _n in vias):
                continue
            if any(n_ != net and _seg_point_dist(a_, b_, c_, d_, vx, vy) < r_ + hw + lclr_
                   for a_, b_, c_, d_, hw, n_ in segs_n):
                continue
            add_track(net, px, py, vx, vy, twb_)
            add_via(net, vx, vy, vd_, vdr_)
            joins.pop()                          # recorded once, with its via, in `made`
            made.append({"net": net, "a": [px, py], "b": [vx, vy], "w": twb_, "via": [vd_, vdr_],
                         "pad": f"{g['ref']}-{pad.GetNumber()}", "bga": True})
            bga_done.add(f"{g['ref']}-{pad.GetNumber()}")
            g["rep"]["dogbones"] += 1
            return True
        if g["vip"] and via_in_ball(pad, g):
            return True
        g["rep"]["failed"].append(pad.GetNumber())
        return False

    for fp in board.GetFootprints():
        grid = bga_grid(fp)
        if grid is None:
            continue
        pitch, idx, cols, rows = grid
        ref = fp.GetReference()
        cy_ = fp.GetCourtyard(pcbnew.F_CrtYd)
        bx = [mm(q.GetPosition().x) for q, _ij in idx]
        by = [mm(q.GetPosition().y) for q, _ij in idx]
        if cy_.OutlineCount():
            bb_ = cy_.BBox()
            box_ = (mm(bb_.GetLeft()), mm(bb_.GetTop()), mm(bb_.GetRight()), mm(bb_.GetBottom()))
            bga_boxes.append(box_)
        else:
            box_ = (min(bx) - pitch, min(by) - pitch, max(bx) + pitch, max(by) + pitch)
        bcx, bcy = (min(bx) + max(bx)) / 2, (min(by) + max(by)) / 2
        rep_ = {"pitch": pitch, "balls": len(idx), "dogbones": 0, "outer_signals": 0, "failed": []}
        g_ = {"ref": ref, "pitch": pitch, "cx": bcx, "cy": bcy, "vd": max(rules["min_via"], 0.45),
              "vdr": max(rules["min_drill"], 0.2), "lclr": max(BGA_CLEARANCE, rules.get("min_clearance", 0.09)) + 0.005,
              "tw": max(rules["min_track"], min(rules["track"], 0.15)), "rep": rep_, "vip": rules.get("via_in_pad")}
        bga_info[ref] = {"pitch": pitch, "box": box_, "balls": (min(bx), min(by), max(bx), max(by)),
                         "lclr": g_["lclr"]}
        for pad, (i, j) in sorted(idx, key=lambda t: min(t[1][0], t[1][1], cols - 1 - t[1][0], rows - 1 - t[1][1])):
            net = pad.GetNetname()
            if not net or net.startswith("unconnected-"):
                continue
            ring = min(i, j, cols - 1 - i, rows - 1 - j)
            if net not in plane_or_gnd and ring == 0:
                rep_["outer_signals"] += 1
                continue
            if net in pair_nets and ring == 1:
                bga_deferred.append((pad, g_))
                continue
            dogbone(pad, g_)
        bga_report[ref] = rep_

    # differential pairs next, before any via can land in their way
    pre_done: set[str] = set(bga_done)
    pair_report: list = []
    if plan.get("diff_pairs"):
        import types
        import diffpair
        ctx = types.SimpleNamespace(
            board=board, nets=nets, pads=pads, rules=rules, clr=clr, segs=segs, segs_n=segs_n, vias=vias,
            made=made, joins=joins, add_track=add_track, path_clear=path_clear, in_rule_area=in_rule_area,
            pre_done=pre_done, keep=_KEEP, x0=x0, y0=y0, w=w, h=h, edge=edge, bx0=x0 + edge, by0=y0 + edge,
            bx1=x0 + w - edge, by1=y0 + h - edge, track_areas=[_bbox_mm(z.Outline()) for z in areas["t"]],
            courtyards=courtyards, bsegs=[], below=below, bga_boxes=bga_boxes, bga=bga_info)
        pair_report = diffpair.route_pairs(ctx, plan["diff_pairs"])
    # pair balls the pair router could not escape: their dog-bones after all (the autorouter's way in)
    routed_pairs = {n for pr in pair_report if pr.get("ok") for n in (pr["p"], pr["n"])}
    for pad, g_ in bga_deferred:
        if pad.GetNetname() in routed_pairs:
            g_["rep"]["pair_escapes"] = g_["rep"].get("pair_escapes", 0) + 1
        elif dogbone(pad, g_):
            pre_done.add(f"{g_['ref']}-{pad.GetNumber()}")

    # thermal: a part's thermal pad (exposed pad, power tab) connects solidly to the planes and,
    # when the footprint has no vias of its own, gets a grid of thermal vias; the pads of the
    # regulators on plane nets connect solidly too (no thermal-relief spokes in the heat path)
    thermal_vias, thermal_pads = 0, []
    hot = set(plan.get("hot_parts", []))
    tvd, tvdr = max(rules["min_via"], 0.5), max(rules["min_drill"], 0.25)
    pitch = max(1.0, tvd + 0.5)
    for fp in board.GetFootprints():
        fpads = [q for q in fp.Pads() if q.GetAttribute() in (pcbnew.PAD_ATTRIB_SMD, pcbnew.PAD_ATTRIB_CONN)]
        ref = fp.GetReference()
        if ref in hot:
            for q in fpads:
                if q.GetNetname() in plane_nets:
                    q.SetLocalZoneConnection(pcbnew.ZONE_CONNECTION_FULL)
        if len(fpads) < 3:
            continue
        sizes_mm2 = sorted(mm(q.GetSize().x) * mm(q.GetSize().y) for q in fpads)
        med = sizes_mm2[len(sizes_mm2) // 2]
        big = max(fpads, key=lambda q: mm(q.GetSize().x) * mm(q.GetSize().y))
        area = mm(big.GetSize().x) * mm(big.GetSize().y)
        if area < max(1.0, 3 * med) or big.GetNetname() not in plane_nets:
            continue
        key = f"{ref}-{big.GetNumber()}"
        big.SetLocalZoneConnection(pcbnew.ZONE_CONNECTION_FULL)
        bb = _bbox_mm(big)
        own = [q for q in fp.Pads() if q.GetAttribute() == pcbnew.PAD_ATTRIB_PTH and q.GetNetname() == big.GetNetname()
               and bb[0] <= mm(q.GetPosition().x) <= bb[2] and bb[1] <= mm(q.GetPosition().y) <= bb[3]]
        thermal_pads.append(key)
        if own:                      # the footprint's thermal-via variant: already there
            for q in own:            # solid too: spokes inside the exposed pad make no sense
                q.SetLocalZoneConnection(pcbnew.ZONE_CONNECTION_FULL)
            pre_done.add(key)
            continue
        nxv = max(1, int((bb[2] - bb[0] - tvd) / pitch + 1e-6) + 1)      # vias fully inside the pad
        nyv = max(1, int((bb[3] - bb[1] - tvd) / pitch + 1e-6) + 1)
        cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
        placed = 0
        for i in range(nxv):
            for j in range(nyv):
                vx, vy = cx + (i - (nxv - 1) / 2) * pitch, cy + (j - (nyv - 1) / 2) * pitch
                if not big.HitTest(pcbnew.VECTOR2I(MM(vx), MM(vy)), 0):
                    continue
                if any(math.hypot(vx - ax, vy - ay) < tvd / 2 + ar + clr for ax, ay, ar, _n in vias):
                    continue
                v = pcbnew.PCB_VIA(board)
                v.SetPosition(pcbnew.VECTOR2I(MM(vx), MM(vy)))
                v.SetWidth(MM(tvd))
                v.SetDrill(MM(tvdr))
                v.SetNet(nets[big.GetNetname()])
                v.SetLocked(True)
                board.Add(v)
                vias.append((vx, vy, tvd / 2, big.GetNetname()))
                made.append({"net": big.GetNetname(), "a": [vx, vy], "b": [vx, vy], "w": 0, "via": [tvd, tvdr],
                             "pad": key, "thermal": True})
                placed += 1
        thermal_vias += placed
        if placed:
            pre_done.add(key)

    # escape stubs: pads boxed in by their footprint's keepout get a short track straight out of it
    stub_end: dict[int, tuple[float, float]] = {}
    for fp in board.GetFootprints():
        kos = [z for z in fp.Zones() if z.GetIsRuleArea() and z.GetDoNotAllowTracks()]
        for z in kos:
            zb = _bbox_mm(z.Outline())
            fcx, fcy = mm(fp.GetPosition().x), mm(fp.GetPosition().y)
            for pad in fp.Pads():
                pb = _bbox_mm(pad)
                if not pad.GetNetname() or not overlaps(zb, pb, 0.0):
                    continue
                px, py = mm(pad.GetPosition().x), mm(pad.GetPosition().y)
                dx, dy = px - fcx, py - fcy
                if abs(dx) >= abs(dy):
                    ux, uy = (1.0 if dx > 0 else -1.0), 0.0
                else:
                    ux, uy = 0.0, (1.0 if dy > 0 else -1.0)
                tw = max(rules["min_track"], min(rules["track"], min(pb[2] - pb[0], pb[3] - pb[1]) * 0.8))
                edge_dist = (zb[2] - px if ux > 0 else px - zb[0]) if ux else (zb[3] - py if uy > 0 else py - zb[1])
                length = edge_dist + clr + tw / 2 + 0.05
                ex, ey = px + ux * length, py + uy * length
                t = pcbnew.PCB_TRACK(board)
                t.SetStart(pcbnew.VECTOR2I(MM(px), MM(py)))
                t.SetEnd(pcbnew.VECTOR2I(MM(ex), MM(ey)))
                t.SetWidth(MM(tw))
                t.SetLayer(pcbnew.F_Cu)
                t.SetNet(nets[pad.GetNetname()])
                t.SetLocked(True)
                board.Add(t)
                segs.append((px, py, ex, ey, tw / 2))
                segs_n.append((px, py, ex, ey, tw / 2, pad.GetNetname()))
                joins.append({"net": pad.GetNetname(), "a": [px, py], "b": [ex, ey], "w": tw})
                stub_end[id(pad)] = (ex, ey)
    escapes = _escape_paths(board, plane_or_gnd, 2 * ESCAPE_BAND_MM if plan.get("placement") == "crowded"
                            else ESCAPE_BAND_MM)
    for pad, fp, pb in pads:
        net = pad.GetNetname()
        if net not in plane_nets or pad.GetAttribute() not in (pcbnew.PAD_ATTRIB_SMD, pcbnew.PAD_ATTRIB_CONN):
            continue
        if f"{fp.GetReference()}-{pad.GetNumber()}" in pre_done:
            continue
        if not pad.IsOnLayer(pcbnew.F_Cu):
            continue
        # exposed pad with thermal vias: the footprint's own through-hole pads reach the plane
        if any(o is not pad and ofp is fp and o.GetNetname() == net and o.GetAttribute() == pcbnew.PAD_ATTRIB_PTH
               and _box_point_dist(pb, (ob[0] + ob[2]) / 2, (ob[1] + ob[3]) / 2) == 0 for o, ofp, ob in pads):
            continue
        px, py = mm(pad.GetPosition().x), mm(pad.GetPosition().y)
        pw = min(pb[2] - pb[0], pb[3] - pb[1])
        if id(pad) in stub_end:
            px, py = stub_end[id(pad)]
            pb = (px - 0.1, py - 0.1, px + 0.1, py + 0.1)
        elif in_rule_area(px, py):   # start the track on the part of the pad outside the keepout
            starts = sorted(((pb[0] + (pb[2] - pb[0]) * i / 10, pb[1] + (pb[3] - pb[1]) * j / 10)
                             for i in range(11) for j in range(11)), key=lambda q: math.hypot(q[0] - px, q[1] - py))
            inner = [q for q in starts if pad.HitTest(pcbnew.VECTOR2I(MM(q[0]), MM(q[1])), MM(-0.08))
                     and not in_rule_area(q[0], q[1])]
            if inner:
                px, py = inner[0]
        cls_w = rules["classes"].get("Power", {}).get("track", rules["track"])
        tw = max(rules["min_track"], min(cls_w, pw * 0.9))
        fcx, fcy = mm(fp.GetPosition().x), mm(fp.GetPosition().y)
        out_dir = (px - fcx, py - fcy)
        n = math.hypot(*out_dir) or 1.0
        out_dir = (out_dir[0] / n, out_dir[1] / n)
        best = None
        # first keep the via off every fine-pitch signal pin's straight escape, then anywhere
        for vd, vdr, free_escapes in [(a, b, f) for f in (True, False) for a, b in sizes]:
            if best is not None:
                break
            r = vd / 2
            for ring in range(1, 21):
                dist = 0.15 * ring + max(pb[2] - pb[0], pb[3] - pb[1]) / 2 + r
                for k in range(24):
                    ang = 2 * math.pi * k / 24
                    vx, vy = px + dist * math.cos(ang), py + dist * math.sin(ang)
                    if not (x0 + edge + r <= vx <= x0 + w - edge - r and y0 + edge + r <= vy <= y0 + h - edge - r):
                        continue
                    ok = True
                    for other, ofp, ob in pads:
                        same = other.GetNetname() == net and other.GetNetname() != ""
                        need_v = r + (0.0 if same else clr)
                        if other is not pad and _box_point_dist(ob, vx, vy) < max(need_v, r + 0.1 if same else need_v):
                            ok = False
                            break
                        if not same and other is not pad and _box_seg_dist(ob, px, py, vx, vy) < tw / 2 + clr:
                            ok = False
                            break
                    if not ok:
                        continue
                    if any(math.hypot(vx - ax, vy - ay) < r + ar + clr for ax, ay, ar, _n in vias):
                        continue
                    if any(_seg_point_dist(a, b, c, d, vx, vy) < r + hw + clr for a, b, c, d, hw in segs):
                        continue
                    if any(n_ != net and _seg_seg_dist(px, py, vx, vy, a_, b_, c_, d_) < hw + tw / 2 + clr
                           for a_, b_, c_, d_, hw, n_ in segs_n):
                        continue
                    if any(_seg_point_dist(px, py, vx, vy, ax, ay) < ar + tw / 2 + clr for ax, ay, ar, n_ in vias if n_ != net):
                        continue
                    if any(_box_point_dist(cb, vx, vy) < r for ref, cb in courtyards.items() if ref != fp.GetReference()):
                        continue
                    if seg_in_rule_area(px, py, vx, vy, tw / 2) or in_rule_area(vx, vy, r + 0.02, "v"):
                        continue
                    if free_escapes and any(n_ != net and (_seg_point_dist(a_, b_, c_, d_, vx, vy) < r + clr + hw or
                                                           _seg_seg_dist(px, py, vx, vy, a_, b_, c_, d_) < tw / 2 + clr + hw)
                                            for a_, b_, c_, d_, hw, n_ in escapes):
                        continue           # neither the via nor its track across a pin's way out
                    cost = dist - 0.3 * (math.cos(ang) * out_dir[0] + math.sin(ang) * out_dir[1])
                    if best is None or cost < best[0]:
                        best = (cost, vx, vy, vd, vdr)
                if best is not None:
                    break
        if best is None:
            # no room for a via: join the nearest pad of the same net and footprint, if the path is clear
            with_via = {m["pad"] for m in made}
            mates = sorted(((math.hypot(mm(o.GetPosition().x) - px, mm(o.GetPosition().y) - py), o)
                            for o, ofp, ob in pads if o is not pad and o.GetNetname() == net
                            and o.GetAttribute() in (pcbnew.PAD_ATTRIB_SMD, pcbnew.PAD_ATTRIB_CONN, pcbnew.PAD_ATTRIB_PTH)),
                           key=lambda t: (f"{t[1].GetParentFootprint().GetReference()}-{t[1].GetNumber()}" not in with_via
                                          and t[1].GetAttribute() != pcbnew.PAD_ATTRIB_PTH, t[0]))
            joined = False
            targets_j = [(d_, (mm(o.GetPosition().x), mm(o.GetPosition().y)), o) for d_, o in mates[:6]]
            targets_j += sorted(((math.hypot(ax - px, ay - py), (ax, ay), None) for ax, ay, ar, n_ in vias
                                 if n_ == net and (ax, ay, ar, n_) not in below), key=lambda t: t[0])[:4]

            def anchored(t):     # a via, a through-hole pad or a pad that has its plane via
                o = t[2]
                return o is None or o.GetAttribute() == pcbnew.PAD_ATTRIB_PTH or \
                    f"{o.GetParentFootprint().GetReference()}-{o.GetNumber()}" in with_via
            targets_j.sort(key=lambda t: (not anchored(t), t[0]))
            for dist, (ox, oy), o in targets_j:
                if dist > 3.0:
                    continue
                if dist < 1e-3:          # a coincident same-net pad (USB-C A1/B12): already joined
                    joined = True
                    break
                if all(_box_seg_dist(ob2, px, py, ox, oy) >= tw / 2 + clr
                       for o2, ofp2, ob2 in pads if o2 is not pad and o2 is not o and o2.GetNetname() != net) \
                        and not seg_in_rule_area(px, py, ox, oy, tw / 2) \
                        and all(_seg_point_dist(px, py, ox, oy, ax, ay) >= ar + tw / 2 + clr
                                for ax, ay, ar, n_ in vias if n_ != net) \
                        and all(_seg_seg_dist(px, py, ox, oy, a_, b_, c_, d_) >= hw + tw / 2 + clr
                                for a_, b_, c_, d_, hw, n_ in segs_n if n_ != net):
                    t = pcbnew.PCB_TRACK(board)
                    t.SetStart(pcbnew.VECTOR2I(MM(px), MM(py)))
                    t.SetEnd(pcbnew.VECTOR2I(MM(ox), MM(oy)))
                    t.SetWidth(MM(tw))
                    t.SetLayer(pcbnew.F_Cu)
                    t.SetNet(nets[net])
                    t.SetLocked(True)
                    board.Add(t)
                    segs.append((px, py, ox, oy, tw / 2))
                    segs_n.append((px, py, ox, oy, tw / 2, net))
                    joins.append({"net": net, "a": [px, py], "b": [ox, oy], "w": tw})
                    joined = True
                    break
            if not joined:
                failed.append((net, f"{fp.GetReference()}-{pad.GetNumber()}", px, py))
            continue
        _c, vx, vy, vd, vdr = best
        t = pcbnew.PCB_TRACK(board)
        t.SetStart(pcbnew.VECTOR2I(MM(px), MM(py)))
        t.SetEnd(pcbnew.VECTOR2I(MM(vx), MM(vy)))
        t.SetWidth(MM(tw))
        t.SetLayer(pcbnew.F_Cu)
        t.SetNet(nets[net])
        t.SetLocked(True)
        board.Add(t)
        v = pcbnew.PCB_VIA(board)
        v.SetPosition(pcbnew.VECTOR2I(MM(vx), MM(vy)))
        v.SetWidth(MM(vd))
        v.SetDrill(MM(vdr))
        v.SetNet(nets[net])
        v.SetLocked(True)
        board.Add(v)
        vias.append((vx, vy, vd / 2, net))
        segs.append((px, py, vx, vy, tw / 2))
        segs_n.append((px, py, vx, vy, tw / 2, net))
        made.append({"net": net, "a": [px, py], "b": [vx, vy], "w": tw, "via": [vd, vdr],
                     "pad": f"{fp.GetReference()}-{pad.GetNumber()}"})
        done += 1
    if plan.get("fanout_file"):
        with open(plan["fanout_file"], "w", encoding="utf-8") as fh:
            json.dump(made + joins, fh)
    # pads without a via: the router connects each to the nearest fanned-out pad of its net
    pairs = []
    for net, pin, px, py in failed:
        cands = [m for m in made if m["net"] == net]
        if cands:
            near = min(cands, key=lambda m: math.hypot(m["a"][0] - px, m["a"][1] - py))
            pairs.append([net, pin, near["pad"]])
    return {"fanout_vias": done, "fanout_failed": [f[1] for f in failed], "route_pairs": pairs,
            "diff_pairs": pair_report, "thermal_vias": thermal_vias, "thermal_pads": thermal_pads,
            "bga": bga_report}


def _box_box_touch(a, b) -> bool:
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _round_pad(o):
    """(x, y, radius) of a circular pad, else None."""
    try:
        shape = o.GetShape(pcbnew.F_Cu)
    except TypeError:
        shape = o.GetShape()
    if shape != pcbnew.PAD_SHAPE_CIRCLE:
        return None
    return mm(o.GetPosition().x), mm(o.GetPosition().y), mm(o.GetSize().x) / 2


def _pad_point_dist(o, ob, x, y) -> float:
    c = _round_pad(o)
    return max(0.0, math.hypot(x - c[0], y - c[1]) - c[2]) if c else _box_point_dist(ob, x, y)


def _pad_seg_dist(o, ob, ax, ay, bx, by) -> float:
    c = _round_pad(o)
    return max(0.0, _seg_point_dist(ax, ay, bx, by, c[0], c[1]) - c[2]) if c else _box_seg_dist(ob, ax, ay, bx, by)


def bga_grid(fp):
    """(pitch, [(pad, (column, row))], columns, rows) for a ball grid array, else None: round SMD
    pads named like A1..AB22 on a square grid of BGA_MAX_PITCH or less."""
    import re
    balls = [q for q in fp.Pads() if q.GetAttribute() == pcbnew.PAD_ATTRIB_SMD
             and re.fullmatch(r"[A-Z]{1,2}\d{1,2}", q.GetNumber() or "")]
    if len(balls) < 16 or len(balls) < 0.8 * len(list(fp.Pads())):
        return None
    if any(abs(q.GetSize().x - q.GetSize().y) > MM(0.01) for q in balls):
        return None
    pts = [(mm(q.GetPosition().x), mm(q.GetPosition().y)) for q in balls]
    pitch = min(math.hypot(a[0] - b[0], a[1] - b[1]) for i, a in enumerate(pts) for b in pts[i + 1:i + 40])
    if pitch > BGA_MAX_PITCH + 1e-6 or pitch < 0.3:
        return None
    x0, y0 = min(p[0] for p in pts), min(p[1] for p in pts)
    idx = [(q, (round((x - x0) / pitch), round((y - y0) / pitch))) for q, (x, y) in zip(balls, pts)]
    cols = max(i for _q, (i, _j) in idx) + 1
    rows = max(j for _q, (_i, j) in idx) + 1
    return pitch, idx, cols, rows


def _escape_paths(board, skip_nets: set[str],
                  reach: float = ESCAPE_BAND_MM) -> list[tuple[float, float, float, float, float, str]]:
    """The straight way out of every fine-pitch IC signal pin: a segment from the pad tip
    reach mm outwards, with the half width of the track that will use it."""
    out = []
    for fp in board.GetFootprints():
        fpads = [q for q in fp.Pads() if q.GetAttribute() == pcbnew.PAD_ATTRIB_SMD]
        if len(fpads) < 8:
            continue
        fcx, fcy = mm(fp.GetPosition().x), mm(fp.GetPosition().y)
        for pad in fpads:
            net = pad.GetNetname()
            if not net or net in skip_nets:
                continue
            px, py = mm(pad.GetPosition().x), mm(pad.GetPosition().y)
            near = min((math.hypot(mm(q.GetPosition().x) - px, mm(q.GetPosition().y) - py)
                        for q in fpads if q is not pad), default=9.0)
            if near > FINE_PITCH:
                continue
            pb = _bbox_mm(pad)
            w, h = pb[2] - pb[0], pb[3] - pb[1]
            if abs(w - h) < 1e-3:                    # a square pad (exposed pad, BGA): no pin row
                continue
            dx, dy = px - fcx, py - fcy
            if w > h:                                # long along x: the pin leaves left or right
                ux, uy, tip = (1.0 if dx > 0 else -1.0), 0.0, w / 2
            else:
                ux, uy, tip = 0.0, (1.0 if dy > 0 else -1.0), h / 2
            ax, ay = px + ux * tip, py + uy * tip
            out.append((ax, ay, ax + ux * reach, ay + uy * reach, min(w, h) * 0.4, net))
    return out


def edge_frame(board, plan: dict) -> None:
    """Rule areas along the board edge: no tracks or vias within the copper-to-edge clearance."""
    x0, y0 = 100.0, 100.0
    w, h = float(plan["board"]["width"]), float(plan["board"]["height"])
    e = float(plan["board"].get("edge_clearance", 0.5))
    for rx0, ry0, rx1, ry1 in [(x0, y0, x0 + w, y0 + e), (x0, y0 + h - e, x0 + w, y0 + h),
                               (x0, y0, x0 + e, y0 + h), (x0 + w - e, y0, x0 + w, y0 + h)]:
        z = pcbnew.ZONE(board)
        z.SetIsRuleArea(True)
        z.SetDoNotAllowTracks(True)
        z.SetDoNotAllowVias(True)
        z.SetDoNotAllowPads(False)
        z.SetDoNotAllowZoneFills(False)
        z.SetDoNotAllowFootprints(False)
        z.SetLayerSet(pcbnew.LSET.AllCuMask())
        z.SetZoneName("edge clearance")
        poly = z.Outline()
        poly.NewOutline()
        for x, y in [(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)]:
            poly.Append(MM(x), MM(y))
        board.Add(z)


def trim_keepouts_for_router(board, clearance: float) -> None:
    """Footprint keepouts that overlap the footprint's own pads (e.g. 'no copper under the
    sensor') are shrunk clear of the pads for the router; the board file keeps the original,
    and track ends inside it are trimmed back to the pad edge after routing."""
    for fp in board.GetFootprints():
        pads = [_bbox_mm(p) for p in fp.Pads()]
        for z in fp.Zones():
            if not z.GetIsRuleArea():
                continue
            r = _bbox_mm(z.Outline())
            hit = [p for p in pads if overlaps(r, p, 0.0)]
            if not hit:
                continue
            if z.GetDoNotAllowTracks():   # pads inside are reached through escape stubs: block the body
                poly = z.Outline()
                poly.RemoveAllContours()
                poly.NewOutline()
                for x, y in [(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])]:
                    poly.Append(MM(x), MM(y))
                continue
            g = clearance + 0.05
            cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
            xs = (max([r[0]] + [p[2] + g for p in hit if (p[0] + p[2]) / 2 < cx]),
                  min([r[2]] + [p[0] - g for p in hit if (p[0] + p[2]) / 2 >= cx]))
            ys = (max([r[1]] + [p[3] + g for p in hit if (p[1] + p[3]) / 2 < cy]),
                  min([r[3]] + [p[1] - g for p in hit if (p[1] + p[3]) / 2 >= cy]))
            a = (xs[0], r[1], xs[1], r[3])
            b = (r[0], ys[0], r[2], ys[1])
            area = lambda q: max(0.0, q[2] - q[0]) * max(0.0, q[3] - q[1])
            best = a if area(a) >= area(b) else b
            if area(best) <= 0 or any(overlaps(best, p, 0.0) for p in pads):
                best = None
            if best is None:  # nothing left: a tiny placeholder far inside the body
                best = (cx - 0.01, cy - 0.01, cx + 0.01, cy + 0.01)
            poly = z.Outline()            # edited in place: the zone owns its outline
            poly.RemoveAllContours()
            poly.NewOutline()
            for x, y in [(best[0], best[1]), (best[2], best[1]), (best[2], best[3]), (best[0], best[3])]:
                poly.Append(MM(x), MM(y))


def trim_track_ends(board) -> int:
    """Shorten track ends that reach into a keepout to the part of their pad outside it."""
    areas = [z for fp in board.GetFootprints() for z in fp.Zones() if z.GetIsRuleArea() and z.GetDoNotAllowTracks()]
    pads = [p for fp in board.GetFootprints() for p in fp.Pads()]
    fixed = 0
    for t in board.GetTracks():
        if isinstance(t, pcbnew.PCB_VIA):
            continue
        for end_is_start in (True, False):
            e = t.GetStart() if end_is_start else t.GetEnd()
            o = t.GetEnd() if end_is_start else t.GetStart()
            zs = [z for z in areas if z.IsOnLayer(t.GetLayer()) and z.Outline().Contains(e)]
            if not zs:
                continue
            pad = next((p for p in pads if p.GetNetCode() == t.GetNetCode() and p.HitTest(e)), None)
            if pad is None:
                continue
            half = t.GetWidth() // 2 + MM(0.01)
            for i in range(1, 201):
                q = pcbnew.VECTOR2I(int(e.x + (o.x - e.x) * i / 200), int(e.y + (o.y - e.y) * i / 200))
                if all(not z.Outline().Contains(q) and z.Outline().SquaredDistance(q) >= half * half for z in zs):
                    if pad.HitTest(q):
                        t.SetStart(q) if end_is_start else t.SetEnd(q)
                        fixed += 1
                    break
    return fixed


def widen_power_tracks(board, plan: dict) -> int:
    """Power nets are routed narrow enough to reach fine-pitch pads; afterwards every segment is
    widened to the class's current-carrying width wherever the clearance allows (so the track
    necks down only where it must)."""
    cls = plan["rules"]["classes"].get("Power", {})
    target = float(cls.get("track_target", cls.get("track", 0)))
    names = set(cls.get("nets", []))
    if not names or target <= float(cls.get("track", 0)) + 1e-6:
        return 0
    clr = float(cls.get("clearance", plan["rules"]["clearance"])) + 0.02
    x0, y0 = 100.0, 100.0
    w, h = float(plan["board"]["width"]), float(plan["board"]["height"])
    edge = float(plan["board"].get("edge_clearance", 0.5))
    pads = []
    for fp in board.GetFootprints():
        for pad in fp.Pads():
            bb = pad.GetBoundingBox()
            pads.append((pad.GetNetname(), pad.GetLayerSet(), (mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom()))))
    items = list(board.GetTracks())
    segs = [(t, mm(t.GetStart().x), mm(t.GetStart().y), mm(t.GetEnd().x), mm(t.GetEnd().y)) for t in items
            if not isinstance(t, pcbnew.PCB_VIA)]
    vias = [(t.GetNetname(), mm(t.GetPosition().x), mm(t.GetPosition().y), mm(t.GetWidth()) / 2) for t in items
            if isinstance(t, pcbnew.PCB_VIA)]
    keepouts = [z for z in list(board.Zones()) + [z for fp in board.GetFootprints() for z in fp.Zones()]
                if z.GetIsRuleArea() and z.GetDoNotAllowTracks()]

    def in_keepout(ax, ay, bx, by, hw, layer) -> bool:
        n = max(2, int(math.hypot(bx - ax, by - ay) / 0.05))
        for z in keepouts:
            if not z.IsOnLayer(layer):
                continue
            o = z.Outline()
            for i in range(n + 1):
                q = pcbnew.VECTOR2I(MM(ax + (bx - ax) * i / n), MM(ay + (by - ay) * i / n))
                if o.Contains(q) or o.SquaredDistance(q) < MM(hw + 0.01) ** 2:
                    return True
        return False

    widened = 0
    for t, ax, ay, bx, by in segs:
        net = t.GetNetname()
        if net not in names or t.IsLocked() or mm(t.GetWidth()) >= target - 1e-6:
            continue
        layer = t.GetLayer()
        cur = mm(t.GetWidth())
        for cand in (target, (target + cur) / 2):
            hw = cand / 2
            if not all(x0 + edge + hw <= v <= x0 + w - edge - hw for v in (ax, bx)) or \
                    not all(y0 + edge + hw <= v <= y0 + h - edge - hw for v in (ay, by)):
                continue
            ok = all(n == net or not ls.Contains(layer) or _box_seg_dist(b, ax, ay, bx, by) >= hw + clr
                     for n, ls, b in pads)
            ok = ok and all(n == net or _seg_point_dist(ax, ay, bx, by, vx, vy) >= hw + vr + clr for n, vx, vy, vr in vias)
            ok = ok and all(o is t or o.GetNetname() == net or o.GetLayer() != layer or
                            _seg_seg_dist(ax, ay, bx, by, cx, cy, dx, dy) >= hw + mm(o.GetWidth()) / 2 + clr
                            for o, cx, cy, dx, dy in segs)
            if ok and in_keepout(ax, ay, bx, by, hw, layer) and not in_keepout(ax, ay, bx, by, cur / 2, layer):
                ok = False
            if ok:
                t.SetWidth(MM(cand))
                widened += 1
                break
    return widened


def split_t_junctions(board) -> int:
    """A track ending in the middle of another track of its net (a T): split the other track
    there, so the joint is a real end point (KiCad flags a T as a dangling end otherwise)."""
    tracks = [t for t in board.GetTracks() if not isinstance(t, pcbnew.PCB_VIA)]
    ends: dict[tuple, int] = {}
    for t in tracks:
        for e in (t.GetStart(), t.GetEnd()):
            ends[(t.GetNetCode(), t.GetLayer(), e.x, e.y)] = ends.get((t.GetNetCode(), t.GetLayer(), e.x, e.y), 0) + 1
    anchors = set()
    for fp in board.GetFootprints():
        for q in fp.Pads():
            anchors.add((q.GetNetCode(), q.GetPosition().x, q.GetPosition().y))
    split = 0
    for t in list(tracks):
        for e in (t.GetStart(), t.GetEnd()):
            key = (t.GetNetCode(), t.GetLayer(), e.x, e.y)
            if ends.get(key, 0) > 1 or (t.GetNetCode(), e.x, e.y) in anchors:
                continue
            for host in tracks:
                if host is t or host.GetNetCode() != t.GetNetCode() or host.GetLayer() != t.GetLayer():
                    continue
                a, b = host.GetStart(), host.GetEnd()
                if (a.x, a.y) == (e.x, e.y) or (b.x, b.y) == (e.x, e.y):
                    continue
                if not host.HitTest(e, 0):
                    continue
                dx, dy = b.x - a.x, b.y - a.y
                L2 = dx * dx + dy * dy
                if L2 == 0:
                    continue
                u = ((e.x - a.x) * dx + (e.y - a.y) * dy) / L2
                if u <= 0.001 or u >= 0.999:
                    continue
                P = pcbnew.VECTOR2I(int(a.x + u * dx), int(a.y + u * dy))
                for s_, e_ in ((a, P), (P, b)):
                    n = pcbnew.PCB_TRACK(board)
                    n.SetStart(s_)
                    n.SetEnd(e_)
                    n.SetWidth(host.GetWidth())
                    n.SetLayer(host.GetLayer())
                    n.SetNet(host.GetNet())
                    n.SetLocked(host.IsLocked())
                    board.Add(n)
                    _KEEP.append(n)
                    tracks.append(n)
                if (e.x, e.y) == (t.GetStart().x, t.GetStart().y):
                    t.SetStart(P)
                else:
                    t.SetEnd(P)
                tracks.remove(host)
                _KEEP.append(host)
                board.Remove(host)
                ends[(t.GetNetCode(), t.GetLayer(), P.x, P.y)] = 3
                split += 1
                break
    return split


def _joins(o, e, w: int) -> bool:
    """Whether the end e of a track of width w is joined to track o the way KiCad's DRC counts it:
    two ends no farther apart than half the narrower width, or e on o's body (a T, which
    split_t_junctions turns into an end point). An end that only lies inside o's wide round end
    cap is a dangling end to the DRC (track_dangling: a 0.15 mm stub ending 0.17 mm from a
    0.35 mm track's end), while a router end 0.06 mm short of a 0.15 mm stub's end is joined."""
    a, b = o.GetStart(), o.GetEnd()
    near = max(2000, min(w, o.GetWidth()) / 2 + 1000)
    if (a - e).EuclideanNorm() <= near or (b - e).EuclideanNorm() <= near:
        return True
    dx, dy = b.x - a.x, b.y - a.y
    L2 = float(dx * dx + dy * dy)
    u = ((e.x - a.x) * dx + (e.y - a.y) * dy) / L2
    if u <= 0.001 or u >= 0.999:          # beside an end: the cap (split_t_junctions leaves it too)
        return False
    px, py = a.x + u * dx, a.y + u * dy
    return math.hypot(e.x - px, e.y - py) <= o.GetWidth() / 2 + 1000


def remove_dangling(board, stubs: bool = False, whole_only: bool = False) -> int:
    """Delete unlocked tracks with an end that touches nothing (router leftovers), repeatedly,
    since removing one can leave its neighbour dangling. stubs: also short locked fan-out stubs
    whose far end nothing joined (only once the repair is done: it may still start there).
    whole_only (with stubs): only those of nets already joined in one piece, which the repair
    will not start from; before the repair, so dead stubs do not wall in the open connections."""
    removed = 0
    whole: dict[str, bool] = {}

    def is_whole(net: str) -> bool:
        if net not in whole:
            import repair
            whole[net] = len(repair.islands(board, net)) <= 1
        return whole[net]
    for _round in range(20):
        board.BuildConnectivity()
        pads = [p for fp in board.GetFootprints() for p in fp.Pads()]
        items = list(board.GetTracks())
        vias = [v for v in items if isinstance(v, pcbnew.PCB_VIA)]
        tracks = [t for t in items if not isinstance(t, pcbnew.PCB_VIA)]
        zones = [z for z in board.Zones() if not z.GetIsRuleArea()]
        gone = []
        for t in tracks:
            if t.GetLength() < 2000:                # zero length (or a sub-micron sliver)
                gone.append(t)
                continue
            if t.GetLength() < t.GetWidth():
                # a sliver inside its neighbour's copper with one end on nothing (KiCad's DRC
                # counts only real ends): it carries no current, remove it even if locked
                def anchored(e):
                    return any(p.GetNetCode() == t.GetNetCode() and p.IsOnLayer(t.GetLayer()) and p.HitTest(e)
                               for p in pads) or any(v.GetNetCode() == t.GetNetCode() and v.HitTest(e) for v in vias) \
                        or any(o is not t and o.GetNetCode() == t.GetNetCode() and o.GetLayer() == t.GetLayer()
                               and ((o.GetStart() - e).EuclideanNorm() < 2000 or (o.GetEnd() - e).EuclideanNorm() < 2000)
                               for o in tracks)
                sa, ea = anchored(t.GetStart()), anchored(t.GetEnd())
                if sa != ea:
                    fixed, loose = (t.GetStart(), t.GetEnd()) if sa else (t.GetEnd(), t.GetStart())
                    # covered by the very track it hangs off (not a T onto another track's body)
                    if any(o is not t and o.GetNetCode() == t.GetNetCode() and o.GetLayer() == t.GetLayer()
                           and min((o.GetStart() - fixed).EuclideanNorm(), (o.GetEnd() - fixed).EuclideanNorm()) < 2000
                           and o.HitTest(loose, 0) for o in tracks):
                        gone.append(t)
                        continue
            if t.IsLocked():
                # a fan-out stub (or a piece of one) whose far end nothing joined: useless copper.
                # Long locked tracks (pair lines) are never taken
                if not stubs or t.GetLength() > pcbnew.FromMM(2.0):
                    continue
                if whole_only and not is_whole(t.GetNetname()):
                    continue
            for e in (t.GetStart(), t.GetEnd()):
                net, layer = t.GetNetCode(), t.GetLayer()
                if any(p.GetNetCode() == net and p.IsOnLayer(layer) and p.HitTest(e) for p in pads):
                    continue
                if any(v.GetNetCode() == net and v.HitTest(e) for v in vias):
                    continue
                if any(o is not t and o.GetNetCode() == net and o.GetLayer() == layer and o.GetStart() != o.GetEnd()
                       and (_joins(o, e, t.GetWidth()) if t.IsLocked() else o.HitTest(e, 1000)) for o in tracks):
                    continue
                if any(z.GetNetCode() == net and z.IsOnLayer(layer) and z.HitTestFilledArea(layer, e) for z in zones):
                    continue
                gone.append(t)
                break
        # a via that copper reaches on one layer only (router leftover): DRC's via_dangling.
        # Its track ends on that layer are joined directly, then it goes
        poured = {z.GetNetCode() for z in zones}
        for v in vias:
            if v.IsLocked() or v.GetNetCode() in poured:
                continue
            c, net = v.GetPosition(), v.GetNetCode()
            ends = [(t, e) for t in tracks if t.GetNetCode() == net and t not in gone
                    for e in (t.GetStart(), t.GetEnd()) if v.HitTest(e)]
            layers = {t.GetLayer() for t, _e in ends}
            on_pad = [p for p in pads if p.GetNetCode() == net and p.HitTest(c)]
            if len(layers) > 1 or any(p.GetAttribute() == pcbnew.PAD_ATTRIB_PTH for p in on_pad):
                continue
            if layers and any(not p.IsOnLayer(next(iter(layers))) for p in on_pad):
                continue              # a pad on another layer: the via joins two layers
            if len({p.GetLayer() for p in on_pad}) > 1:
                continue
            if layers:
                lay = next(iter(layers))
                for t, e in ends:
                    if e != c:
                        j = pcbnew.PCB_TRACK(board)
                        j.SetStart(c)
                        j.SetEnd(e)
                        j.SetWidth(t.GetWidth())
                        j.SetLayer(lay)
                        j.SetNet(t.GetNet())
                        board.Add(j)
            gone.append(v)
        if not gone:
            break
        for t in gone:
            board.Remove(t)
            _KEEP.append(t)
        removed += len(gone)
    return removed


def one_layer_vias(board) -> list[dict]:
    """After the fill: vias that copper (tracks, pads, filled pours) reaches on fewer than two
    layers carry no current (DRC via_dangling): remove them. Returns what was removed."""
    pads = [p for fp in board.GetFootprints() for p in fp.Pads()]
    zones = [z for z in board.Zones() if not z.GetIsRuleArea() and z.IsFilled()]
    tracks = [t for t in board.GetTracks() if not isinstance(t, pcbnew.PCB_VIA)]
    gone = []
    for v in [t for t in board.GetTracks() if isinstance(t, pcbnew.PCB_VIA)]:
        c, net = v.GetPosition(), v.GetNetCode()
        layers = {t.GetLayer() for t in tracks if t.GetNetCode() == net and (v.HitTest(t.GetStart()) or v.HitTest(t.GetEnd()))}
        for p in pads:
            if p.GetNetCode() == net and p.HitTest(c):
                layers |= {-1, -2} if p.GetAttribute() == pcbnew.PAD_ATTRIB_PTH else {p.GetLayer()}
        for z in zones:
            if z.GetNetCode() == net:
                layers |= {lid for lid in z.GetLayerSet().Seq() if z.HitTestFilledArea(lid, c)}
        if len(layers) < 2:
            gone.append(v)
    out = []
    for v in gone:
        out.append({"net": v.GetNetname(), "xy": [round(mm(v.GetPosition().x) - 100, 2), round(mm(v.GetPosition().y) - 100, 2)]})
        board.Remove(v)
        _KEEP.append(v)
    return out


def place(plan: dict) -> None:
    if os.path.exists(plan["pcb"]):
        os.remove(plan["pcb"])
    board = pcbnew.NewBoard(plan["pcb"])   # attached to the project: rules are saved in .kicad_pro
    setup_board(board, plan)
    nets: dict[str, object] = {}
    for name in plan["nets"]:
        ni = pcbnew.NETINFO_ITEM(board, name)
        board.Add(ni)
        nets[name] = ni
    pad_net: dict[tuple[str, str], str] = {}
    for name, members in plan["nets"].items():
        for ref, num in members:
            pad_net[(ref, num)] = name
    libs = plan.get("libraries", {})
    parts: dict[str, Part] = {}
    for item in plan["parts"]:
        fp = load_fp(item["footprint"], libs)
        fp.SetReference(item["ref"])
        fp.SetValue(item["value"])
        for key, val in item.get("fields", {}).items():
            fp.SetField(key, val)
            f = fp.GetField(key)
            if f is not None:
                f.SetVisible(False)
                f.SetLayer(pcbnew.F_Fab)
        if "Datasheet" in [f.GetName() for f in fp.GetFields()]:
            fp.SetField("Datasheet", item.get("datasheet", "~"))
        fp.SetExcludedFromBOM(not item.get("in_bom", True))
        parts[item["ref"]] = Part(item["ref"], fp, item["block"])
    pl = Placer(plan, parts, pad_net)
    holes = [r for r in parts if r.startswith("H") and "MountingHole" in str(parts[r].fp.GetFPID().GetLibItemName())]
    if holes:
        pl.place_holes(holes, float(plan["board"].get("hole_inset", 3.5)))
    for i, ref in enumerate(plan.get("edge_parts", [])):
        pl.place_edge(ref, plan.get("edge_side", {}).get(ref, "top"), 0.5)
    fids = [r for r in parts if r.startswith("FID")]
    if fids:
        pl.place_fiducials(fids)
    holes = holes + [r for r in fids if parts[r].placed]
    blocks: dict[str, list[str]] = {}
    for ref, p in parts.items():
        if ref not in holes:
            blocks.setdefault(p.block, []).append(ref)
    order = [b for b in blocks if any(parts[r].placed for r in blocks[b])]
    pending = [b for b in blocks if b not in order]
    for b in order:
        pl.cluster(blocks[b])
    if pending:  # the biggest block first (usually the MCU): it is the hardest to fit later
        pending.sort(key=lambda b: -sum(parts[r].n_pads for r in blocks[b]))
        pl.cluster(blocks[pending.pop(0)])
    while pending:  # next: the block with most connections to what is placed
        def score(b):
            n = 0
            for r in blocks[b]:
                for net in pl.nets_of(r) - GROUND:
                    n += sum(1 for o in pl.net_parts.get(net, ()) if parts[o].placed)
            return (-n, -sum(parts[r].n_pads for r in blocks[b]))
        pending.sort(key=score)
        b = pending.pop(0)
        pl.cluster(blocks[b])
    for ref, p in parts.items():
        p.fp.SetPosition(pcbnew.VECTOR2I(MM(p.x), MM(p.y)))
        p.fp.SetOrientationDegrees(p.rot)
        board.Add(p.fp)
        for pad in p.fp.Pads():
            net = pad_net.get((ref, pad.GetNumber()))
            if net:
                pad.SetNet(nets[net])
    outline(board, plan)
    edge_frame(board, plan)
    for layer_name, net in plan.get("planes", {}).items():
        layer = board.GetLayerID(layer_name)
        if layer_name not in ("F.Cu", "B.Cu"):
            board.SetLayerType(layer, pcbnew.LT_POWER)
        add_zone(board, layer, nets[net], plan, priority=0)
    fan = fanout(board, plan, nets, set(plan.get("planes", {}).values()) - {None}) \
        if plan.get("planes") or plan.get("critical_nets") or plan.get("diff_pairs") else {}
    out = plan["pcb"]
    board.BuildConnectivity()
    pcbnew.SaveBoard(out, board)
    if plan.get("dsn"):
        trim_keepouts_for_router(board, plan["rules"]["clearance"])   # in memory only, after saving
        ok = pcbnew.ExportSpecctraDSN(board, plan["dsn"])
        if not ok:
            raise SystemExit("DSN export failed")
    summary = {r: {"x": round(p.x - 100, 3), "y": round(p.y - 100, 3), "rot": p.rot} for r, p in parts.items()}
    print(json.dumps({"placed": summary, **fan}))


def reapply_fanout(board, plan: dict) -> None:
    path = plan.get("fanout_file")
    if not path or not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        items = json.load(fh)
    plane_nets = {it["net"] for it in items}
    have = set()
    for t in board.GetTracks():
        if isinstance(t, pcbnew.PCB_VIA):
            have.add(("v", t.GetPosition().x, t.GetPosition().y))
        else:
            have.add(("t", min((t.GetStart().x, t.GetStart().y), (t.GetEnd().x, t.GetEnd().y)),
                      max((t.GetStart().x, t.GetStart().y), (t.GetEnd().x, t.GetEnd().y))))
    nets = {n: board.FindNet(n) for n in plane_nets}
    for it in items:
        a = (MM(it["a"][0]), MM(it["a"][1]))
        b = (MM(it["b"][0]), MM(it["b"][1]))
        if ("t", min(a, b), max(a, b)) in have and ("via" not in it or ("v", b[0], b[1]) in have):
            continue   # the router kept it
        if it.get("thermal") or it.get("alone"):        # a via on its own (thermal, pair crossover)
            if ("v", b[0], b[1]) not in have:
                v = pcbnew.PCB_VIA(board)
                v.SetPosition(pcbnew.VECTOR2I(b[0], b[1]))
                v.SetWidth(MM(it["via"][0]))
                v.SetDrill(MM(it["via"][1]))
                v.SetNet(nets[it["net"]])
                v.SetLocked(True)
                board.Add(v)
            continue
        t = pcbnew.PCB_TRACK(board)
        t.SetStart(pcbnew.VECTOR2I(MM(it["a"][0]), MM(it["a"][1])))
        t.SetEnd(pcbnew.VECTOR2I(MM(it["b"][0]), MM(it["b"][1])))
        t.SetWidth(MM(it["w"]))
        t.SetLayer(board.GetLayerID(it.get("layer", "F.Cu")))
        t.SetNet(nets[it["net"]])
        t.SetLocked(True)
        board.Add(t)
        if "via" in it and ("v", b[0], b[1]) not in have:
            v = pcbnew.PCB_VIA(board)
            v.SetPosition(pcbnew.VECTOR2I(MM(it["b"][0]), MM(it["b"][1])))
            v.SetWidth(MM(it["via"][0]))
            v.SetDrill(MM(it["via"][1]))
            v.SetNet(nets[it["net"]])
            v.SetLocked(True)
            board.Add(v)


def _bbox_mm(item):
    bb = item.BBox() if isinstance(item, pcbnew.SHAPE_POLY_SET) else item.GetBoundingBox()
    return (mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom()))


def tidy_silk(board, plan: dict) -> None:
    """Reference designators: small, placed next to their part where they touch no pad, no via,
    no other text and no other silkscreen; hidden (kept on the Fab layer) if no spot is free."""
    size = MM(plan["rules"].get("silk_text", 0.8))
    thick = MM(plan["rules"].get("silk_line", 0.12))
    gap = 0.15
    pads = [_bbox_mm(p) for fp in board.GetFootprints() for p in fp.Pads()]
    for t in board.GetTracks():                    # text over a via prints badly on the bump
        if isinstance(t, pcbnew.PCB_VIA):
            vx, vy, vr = mm(t.GetPosition().x), mm(t.GetPosition().y), mm(t.GetWidth(pcbnew.F_Cu)) / 2
            pads.append((vx - vr, vy - vr, vx + vr, vy + vr))
    silk = []
    for fp in board.GetFootprints():
        for g in fp.GraphicalItems():
            if g.GetLayer() == pcbnew.F_SilkS and not isinstance(g, pcbnew.PCB_TEXT):
                silk.append(_bbox_mm(g))
    edge = board.GetBoardEdgesBoundingBox()
    ex0, ey0, ex1, ey1 = mm(edge.GetLeft()) + 0.3, mm(edge.GetTop()) + 0.3, mm(edge.GetRight()) - 0.3, mm(edge.GetBottom()) - 0.3
    holes = [_bbox_mm(fp) for fp in board.GetFootprints() if "MountingHole" in str(fp.GetFPID().GetLibItemName())]
    texts: list[tuple[float, float, float, float]] = []
    hidden = []
    for fp in sorted(board.GetFootprints(), key=lambda f: -len(f.Pads())):
        fp.Value().SetVisible(False)
        ref = fp.Reference()
        if fp.GetReference().startswith("TP"):     # a test point is labelled with its net
            ref.SetVisible(False)
            ref = fp.Value()
            ref.SetLayer(pcbnew.F_SilkS)
            ref.SetVisible(True)
        ref.SetTextSize(pcbnew.VECTOR2I(size, size))
        ref.SetTextThickness(thick)
        if "MountingHole" in str(fp.GetFPID().GetLibItemName()) or fp.GetReference().startswith("FID"):
            ref.SetVisible(False)
            continue
        cy = fp.GetCourtyard(pcbnew.F_CrtYd)
        cbb = cy.BBox() if cy.OutlineCount() else fp.GetBoundingBox(False)
        x0, y0, x1, y1 = mm(cbb.GetLeft()), mm(cbb.GetTop()), mm(cbb.GetRight()), mm(cbb.GetBottom())
        cx, cyy = (x0 + x1) / 2, (y0 + y1) / 2
        th = mm(size)
        tw = 0.75 * th * len(ref.GetText()) + 0.2
        cands = []
        for sh in SILK_SHIFTS:                     # centred first, then slid along the side
            cands += [(cx + sh, y0 - th / 2 - 0.1, 0), (cx + sh, y1 + th / 2 + 0.1, 0),
                      (x0 - tw / 2 - 0.1, cyy + sh, 0), (x1 + tw / 2 + 0.1, cyy + sh, 0),
                      (x0 - th / 2 - 0.1, cyy + sh, 90), (x1 + th / 2 + 0.1, cyy + sh, 90)]
        placed = False
        for tx, ty, ang in cands:
            ref.SetTextAngleDegrees(ang)
            ref.SetPosition(pcbnew.VECTOR2I(MM(tx), MM(ty)))
            ref.SetHorizJustify(pcbnew.GR_TEXT_H_ALIGN_CENTER)
            ref.SetVertJustify(pcbnew.GR_TEXT_V_ALIGN_CENTER)
            try:                                   # the strokes as drawn, not an estimate
                ib = ref.GetEffectiveTextShape().BBox()
                box = (mm(ib.GetLeft()), mm(ib.GetTop()), mm(ib.GetRight()), mm(ib.GetBottom()))
            except Exception:
                w_, h_ = (tw, th) if ang == 0 else (th, tw)
                box = (tx - w_ / 2, ty - h_ / 2, tx + w_ / 2, ty + h_ / 2)
            if box[0] < ex0 or box[1] < ey0 or box[2] > ex1 or box[3] > ey1:
                continue
            if any(overlaps(box, o, gap) for o in pads + silk + texts + holes):
                continue
            texts.append(box)
            placed = True
            break
        if not placed:
            ref.SetVisible(False)
            hidden.append(fp.GetReference())
    return hidden


def sim_inputs(board, plan: dict) -> dict:
    """What the host-side simulation needs from the finished board: part centres, how much of
    each copper layer is copper, and the length of each buck's hot loop."""
    x0, y0 = 100.0, 100.0
    w, h = float(plan["board"]["width"]), float(plan["board"]["height"])
    parts = {}
    for fp in board.GetFootprints():
        cy = fp.GetCourtyard(pcbnew.F_CrtYd)
        bb = cy.BBox() if cy.OutlineCount() else fp.GetBoundingBox(False)
        parts[fp.GetReference()] = [round(mm(bb.GetCenter().x) - x0, 2), round(mm(bb.GetCenter().y) - y0, 2)]
    cover = {}
    n = int(plan["board"]["layers"])
    names = ["F.Cu"] + [f"In{i}.Cu" for i in range(1, n - 1)] + ["B.Cu"]
    for nm in names:
        lid = board.GetLayerID(nm)
        area = 0.0
        for z in board.Zones():
            if not z.GetIsRuleArea() and z.IsOnLayer(lid):
                try:
                    area += z.GetFilledPolysList(lid).Area() / 1e12
                except Exception:
                    pass
        area += sum(mm(t.GetLength()) * mm(t.GetWidth()) for t in board.GetTracks()
                    if not isinstance(t, pcbnew.PCB_VIA) and t.GetLayer() == lid)
        cover[nm] = round(min(1.0, area / (w * h)), 3)

    def pads_on(ref, net):
        fp = board.FindFootprintByReference(ref)
        if fp is None:
            return []
        return [(mm(p.GetPosition().x), mm(p.GetPosition().y)) for p in fp.Pads()
                if p.GetNetname().lstrip("/") == net.lstrip("/")]
    loops = []
    gnd = plan.get("gnd_net", "GND")
    for lp in plan.get("hot_loops", []):
        best = None
        for ic_v in pads_on(lp["ic"], lp["net"]):
            for ic_g in pads_on(lp["ic"], gnd):
                for cap in lp["caps"]:
                    for cv in pads_on(cap, lp["net"]):
                        for cg in pads_on(cap, gnd):
                            L = math.hypot(cv[0] - ic_v[0], cv[1] - ic_v[1]) + math.hypot(cg[0] - ic_g[0], cg[1] - ic_g[1]) \
                                + math.hypot(cv[0] - cg[0], cv[1] - cg[1])
                            if best is None or L < best:
                                best = L
        if best is not None:
            loops.append({"ic": lp["ic"], "length_mm": round(best, 2)})
    return {"parts": parts, "cover": cover, "loops": loops}


def do_import(plan: dict) -> None:
    board = pcbnew.LoadBoard(plan["pcb"])
    if plan.get("ses") and os.path.exists(plan["ses"]):
        ok = pcbnew.ImportSpecctraSES(board, plan["ses"])
        if not ok:
            raise SystemExit("SES import failed")
    reapply_fanout(board, plan)
    trimmed = trim_track_ends(board)
    dangling = remove_dangling(board)
    t_split = split_t_junctions(board)
    widened = widen_power_tracks(board, plan)
    dangling += remove_dangling(board, stubs=True, whole_only=True)   # dead stubs out of the repair's way
    import repair
    board.BuildConnectivity()
    netmap = {n: board.FindNet(n) for n in {t.GetNetname() for t in board.GetTracks()}
              | {q.GetNetname() for fp in board.GetFootprints() for q in fp.Pads()} if n}
    repaired = repair.repair(board, plan, netmap, _KEEP)
    if any(r.get("ripped_up") for r in repaired):     # ripped segments can leave stubs and T's
        board.BuildConnectivity()
        t_split += split_t_junctions(board)       # splitting can leave a sliver past the T: then clean
        dangling += remove_dangling(board)
    dangling += remove_dangling(board, stubs=True)
    import tune
    length_groups = tune.match_groups(board, plan, _KEEP)
    import emi
    gnd = board.FindNet(plan.get("gnd_net", "GND"))
    keepback = emi.pair_keepback(board, plan, max(0.5, 3 * min([dp["gap"] for dp in plan.get("diff_pairs", [])] or [0.2])))
    # GND pours on the outer layers (on 2 layers the bottom one is the plane already)
    have = {(z.GetLayer(), z.GetNetname()) for z in board.Zones() if not z.GetIsRuleArea()}
    if gnd is not None:
        for layer in (pcbnew.F_Cu, pcbnew.B_Cu):
            if (layer, gnd.GetNetname()) not in have:
                add_zone(board, layer, gnd, plan, priority=0)
    # inner signal layers the router did not need: GND pour (more shielding, balanced copper)
    used = {t.GetLayer() for t in board.GetTracks() if not isinstance(t, pcbnew.PCB_VIA)}
    poured = []
    for lname in plan.get("inner_signal_layers", []):
        layer = board.GetLayerID(lname)
        if gnd is not None and layer not in used:
            add_zone(board, layer, gnd, plan, priority=0)
            poured.append(lname)
    # ground pads of ICs and diodes connect solidly to the pours (tracks can block thermal spokes;
    # two-pad passives keep their thermal relief so they do not tombstone in reflow)
    for fp in board.GetFootprints():
        fpads = list(fp.Pads())
        if len(fpads) >= 3:
            for q in fpads:
                if q.GetNetname() == plan.get("gnd_net", "GND") and q.GetAttribute() == pcbnew.PAD_ATTRIB_SMD:
                    q.SetLocalZoneConnection(pcbnew.ZONE_CONNECTION_FULL)
    voids = emi.plane_voids(board, plan)
    filler = pcbnew.ZONE_FILLER(board)
    filler.Fill(board.Zones())
    board.BuildConnectivity()
    fed = repair.plane_orphans(board, plan, netmap, _KEEP)
    repaired += fed
    stitched = emi.stitch(board, plan, gnd) if gnd is not None else 0
    if stitched or fed:
        filler = pcbnew.ZONE_FILLER(board)
        filler.Fill(board.Zones())
    board.BuildConnectivity()
    dead_vias = one_layer_vias(board)
    if dead_vias:
        filler = pcbnew.ZONE_FILLER(board)
        filler.Fill(board.Zones())
        board.BuildConnectivity()
    hidden = tidy_silk(board, plan)                # last: every via (stitching too) is in place
    import fabdata
    silk_issues = fabdata.silk_check(board)
    assembly = fabdata.assembly(board)
    rpath = emi.return_path(board, plan)
    layout = layout_check.check(board, plan)
    sim = sim_inputs(board, plan)
    pcbnew.SaveBoard(plan["pcb"], board)
    tracks = [t for t in board.GetTracks()]
    vias = [t for t in tracks if isinstance(t, pcbnew.PCB_VIA)]
    length = sum(mm(t.GetLength()) for t in tracks if not isinstance(t, pcbnew.PCB_VIA))
    per_net: dict[str, float] = {}
    for t in tracks:
        if not isinstance(t, pcbnew.PCB_VIA):
            per_net[t.GetNetname()] = per_net.get(t.GetNetname(), 0.0) + mm(t.GetLength())
    print(json.dumps({"tracks": len(tracks) - len(vias), "vias": len(vias), "length_mm": round(length, 1),
                      "hidden_refs": hidden, "trimmed_ends": trimmed, "removed_dangling": dangling, "t_junctions_split": t_split,
                      "widened_power": widened, "gnd_poured": poured, "stitch_vias": stitched,
                      "pour_keepback": keepback, "return_path": rpath, "layout": layout, "repaired": repaired,
                      "sim": sim, "dead_vias": dead_vias, "silk_issues": silk_issues, "assembly": assembly,
                      "length_groups": length_groups,
                      "net_length": {k: round(v, 2) for k, v in per_net.items()}}))


if __name__ == "__main__":
    stage, path = sys.argv[1], sys.argv[2]
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    {"place": place, "import": do_import}[stage](data)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
