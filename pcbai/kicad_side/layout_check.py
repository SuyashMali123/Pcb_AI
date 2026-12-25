"""Placement quality measured on the finished board (KiCad's Python, imported by board.py).

The distances a reviewer looks at first, as the gap between the copper of the two pads:

- every IC supply pin (symbol type power_in) has a small (<= 1 uF) capacitor on its net within
  2 mm (supply pins closer than 2 mm to each other may share one);
- bulk capacitors within 6 mm of the IC they belong to;
- a switching regulator's small input capacitor within 2 mm of its VIN pin, bulk input
  capacitors within 3 mm (the hot loop: its current switches at MHz and the loop area is what
  radiates; the small capacitor carries the fastest edges);
- the inductor within 2 mm of the switch pin (the switch node is the noisiest copper);
- the feedback divider within 3 mm of the FB pin (it picks up noise otherwise);
- a crystal within 4 mm of the MCU's oscillator pins;
- every connector on a board edge has its mating face (where the plug or wire goes in) at that
  edge, within 1 mm, facing out.
"""
from __future__ import annotations

import math
import re

import pcbnew

PIN_CAP_MM = 2.0
SHARE_MM = 2.0
BULK_MM = 6.0
HOT_LOOP_MM = 2.0          # the small (high-frequency) input capacitor
HOT_LOOP_BULK_MM = 3.0     # a bulk input capacitor next to it
INDUCTOR_MM = 2.0
FEEDBACK_MM = 3.0
CRYSTAL_MM = 4.0
EDGE_MM = 1.0              # connector mating face (courtyard) to the board edge
MATING_RATIO = 1.25        # the mating side reaches this much further from the pins than the back
SMALL_CAP_F = 1.0e-6
UNITS = {"p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3}


def mm(v: int) -> float:
    return pcbnew.ToMM(v)


def farads(value: str) -> float | None:
    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*([pnuµm]?)(\d*)", value)
    if not m:
        return None
    v = float(m.group(1)) * UNITS.get(m.group(2), 1.0)
    if m.group(3):                                   # 4u7 style
        v += float("0." + m.group(3)) * UNITS.get(m.group(2), 1.0)
    return v


def mating_side(box: tuple, pads: list[tuple[float, float]]) -> str | None:
    """Which side of a connector's body the plug or wire goes into: the side reaching furthest
    from its pins (a right-angle connector's pins are at the back; the housing runs forward to the
    opening). None when the body is about symmetric around the pins (vertical connectors)."""
    if not pads:
        return None
    cx = sum(p[0] for p in pads) / len(pads)
    cy = sum(p[1] for p in pads) / len(pads)
    x0, y0, x1, y1 = box
    reach = {"top": cy - y0, "bottom": y1 - cy, "left": cx - x0, "right": x1 - cx}
    back = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}
    # front-to-back on each axis on its own (a long pin row must not hide a short asymmetry)
    side = max(reach, key=lambda k: reach[k] - reach[back[k]])
    return side if reach[side] > MATING_RATIO * reach[back[side]] + 0.2 else None


def edge_marker(fp):
    """Position (mm) of a footprint's 'PCB Edge' marker text, if it has one."""
    for it in fp.GraphicalItems():
        if isinstance(it, pcbnew.PCB_TEXT) and "edge" in it.GetText().lower():
            return mm(it.GetPosition().x), mm(it.GetPosition().y)
    return None


def connectors(board, plan: dict) -> list[dict]:
    """Edge connectors: mating face on the edge the spec asked for, facing out."""
    out = []
    edge = board.GetBoardEdgesBoundingBox()
    bx0, by0, bx1, by1 = mm(edge.GetLeft()), mm(edge.GetTop()), mm(edge.GetRight()), mm(edge.GetBottom())
    sides = plan.get("edge_side", {})
    for ref in plan.get("edge_parts", []):
        fp = board.FindFootprintByReference(ref)
        if fp is None:
            continue
        want = sides.get(ref, "top")
        marker = edge_marker(fp)
        cy_ = fp.GetCourtyard(pcbnew.F_CrtYd)
        bb = cy_.BBox() if cy_.OutlineCount() else fp.GetBoundingBox(False)
        box = (mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom()))
        if marker:
            x, y = marker
            d = {"top": abs(y - by0), "bottom": abs(by1 - y), "left": abs(x - bx0), "right": abs(bx1 - x)}[want]
            face, note = want, "PCB-edge mark of the footprint"
        else:
            pads = [(mm(p.GetPosition().x), mm(p.GetPosition().y)) for p in fp.Pads() if p.GetNumber()]
            face = mating_side(box, pads)
            if face is None:
                continue                       # vertical connector: no mating direction to check
            d = {"top": box[1] - by0, "bottom": by1 - box[3], "left": box[0] - bx0, "right": bx1 - box[2]}[want]
            note = "mating face from the body around the pins"
        ok_face = face == want
        out.append({"kind": "connector", "ref": ref, "target": f"{want} edge", "dist_mm": round(max(d, 0.0), 2),
                    "limit_mm": EDGE_MM, "ok": ok_face and d <= EDGE_MM + 1e-6,
                    "note": note if ok_face else f"opening faces {face}, not the {want} edge"})
    return out


def bare(net: str) -> str:
    return net.split("/")[-1]


def check(board, plan: dict) -> list[dict]:
    block = {p["ref"]: p["block"] for p in plan.get("parts", [])}
    gnd = plan.get("gnd_net", "GND")
    rails = {bare(n) for n in plan.get("rails", [])} or set()
    pads: dict[str, list[tuple[str, str, float, float]]] = {}     # ref -> (number, net, x, y)
    values = {}
    for fp in board.GetFootprints():
        ref = fp.GetReference()
        values[ref] = fp.GetValue()
        pads[ref] = []
        for p in fp.Pads():
            if p.GetNetname():
                bb = p.GetBoundingBox()
                pads[ref].append((p.GetNumber(), bare(p.GetNetname()), mm(bb.GetLeft()), mm(bb.GetTop()),
                                  mm(bb.GetRight()), mm(bb.GetBottom())))
    supply = plan.get("supply_pins", {})

    def dist(a, b):              # copper gap between two pads (0 if they touch)
        return math.hypot(max(a[2] - b[4], 0.0, b[2] - a[4]), max(a[3] - b[5], 0.0, b[3] - a[5]))

    caps = {}
    for ref, ps in pads.items():
        if ref.startswith("C") and len(ps) == 2 and any(p[1] == gnd for p in ps):
            rail_pad = next((p for p in ps if p[1] != gnd), None)
            if rail_pad:
                caps[ref] = (rail_pad, farads(values[ref]) or 0.0)
    ics = [r for r in pads if r.startswith("U")]
    if not rails:
        rails = {c[0][1] for c in caps.values()}
    out = []

    def item(kind, ref, target, d, limit, note=""):
        out.append({"kind": kind, "ref": ref, "target": target, "dist_mm": round(d, 2), "limit_mm": limit,
                    "ok": d <= limit + 1e-6, "note": note})

    # BGAs: inner balls are reached through their dog-bone via and the plane, so each small
    # capacitor on a BGA rail is measured to the package edge (courtyard)
    bgas = {}
    for fp in board.GetFootprints():
        if fp.GetReference() in ics and "BGA" in str(fp.GetFPID().GetLibItemName()).upper():
            cy = fp.GetCourtyard(pcbnew.F_CrtYd)
            bb = cy.BBox() if cy.OutlineCount() else fp.GetBoundingBox(False)
            bgas[fp.GetReference()] = ("", "", mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom()))
    for u, edge in bgas.items():
        for rail in sorted({p[1] for p in pads[u] if p[0] in supply.get(u, []) and p[1] != gnd}):
            for r, c in sorted(caps.items()):
                if c[0][1] == rail and 0 < c[1] <= SMALL_CAP_F and block.get(r) == block.get(u):
                    item("decoupling", r, f"{u} package edge ({rail})", dist(c[0], edge), PIN_CAP_MM,
                         "BGA: measured to the package; the ball is reached through its via and the plane")
    # supply pins: a small capacitor within reach of each (or of a pin next to it)
    for u in ics:
        if u in plan.get("esd_parts", []) or u in bgas:
            continue
        sup = [p for p in pads[u] if p[0] in supply.get(u, []) and p[1] != gnd]
        served: list[tuple] = []
        for p in sorted(sup, key=lambda q: (q[1], q[2], q[3], q[0])):
            if any(s[1] == p[1] and dist(s, p) <= SHARE_MM for s in served):
                continue
            small = [(dist(c[0], p), r) for r, c in caps.items() if c[0][1] == p[1] and 0 < c[1] <= SMALL_CAP_F]
            if not small:
                continue                    # no small cap on that rail at all: the schematic check's job
            d, r = min(small)
            item("decoupling", r, f"{u}-{p[0]} ({p[1]})", d, PIN_CAP_MM)
            served.append(p)
    # bulk capacitors near an IC of their block on the same rail
    for r, (cp, f) in caps.items():
        if f <= SMALL_CAP_F:
            continue
        mates = [(dist(cp, p), u, p) for u in ics if block.get(u) == block.get(r) for p in pads[u] if p[1] == cp[1]]
        if mates:
            d, u, p = min(mates)
            item("bulk", r, f"{u}-{p[0]} ({p[1]})", d, BULK_MM)
    # switching regulators: input loop, switch node, feedback
    for u in ics:
        blk = block.get(u, "")
        if not blk.startswith("buck_"):
            continue
        vin = plan.get("reg_inputs", {}).get(u, "VBUS")
        vin_pads = [p for p in pads[u] if p[1] == bare(vin) and p[0] in supply.get(u, [p[0]])]
        for r, (cp, f) in caps.items():
            if block.get(r) == blk and cp[1] == bare(vin) and vin_pads:
                d = min(dist(cp, p) for p in vin_pads)
                item("hot_loop", r, f"{u} VIN ({bare(vin)})", d,
                     HOT_LOOP_MM if f <= SMALL_CAP_F else HOT_LOOP_BULK_MM)
        sw = [p for p in pads[u] if p[1].startswith("SW_")]
        for r, ps in pads.items():
            if r.startswith("L") and sw:
                lp = [p for p in ps if p[1] == sw[0][1]]
                if lp:
                    item("switch_node", r, f"{u} SW", min(dist(a, b) for a in lp for b in sw), INDUCTOR_MM)
        fb = [p for p in pads[u] if p[1].startswith("FB_")]
        for r, ps in pads.items():
            if r.startswith("R") and fb:
                rp = [p for p in ps if p[1] == fb[0][1]]
                if rp:
                    item("feedback", r, f"{u} FB", min(dist(a, b) for a in rp for b in fb), FEEDBACK_MM)
    # crystals
    for y in (r for r in pads if r.startswith("Y")):
        nets = {p[1] for p in pads[y]} - {gnd}
        mates = [(dist(a, b), u) for u in ics for a in pads[y] for b in pads[u] if b[1] in nets]
        if mates:
            d, u = min(mates)
            item("crystal", y, u, d, CRYSTAL_MM)
    return out + connectors(board, plan)
