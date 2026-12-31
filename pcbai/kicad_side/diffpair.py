"""Differential pairs (USB D+/D-), routed before anything else on the board.

Runs inside KiCad's Python (imported by board.py). For each pair:

1. the chain of parts on both nets, starting at the connector (e.g. J1 -> ESD U4 -> MCU U1);
2. connector breakout: a USB-C receptacle has each line twice (A6/B6, A7/B7) interleaved; one
   net is joined on the edge side of the pads, the other on the board side, so both leave the
   connector side by side;
3. flow-through parts (an ESD array with each line on two pins): the line runs straight under
   the part, and a pin of another net that sits between the two lines (VBUS, GND) gets its via
   first, so it does not cut the pair;
4. between parts: the two tracks run coupled at the gap that gives the target impedance, on a
   grid search with 45-degree corners and a cost on every bend; short hops go net by net;
5. length matching: the shorter track gets 45-degree bumps until the skew is within tolerance,
   on whichever layer its segments run (top, inner or bottom).

The top layer first, without vias in the pair. Where it has no room, the pair drops through a via
per line (with a ground via beside them for the return current) to an inner signal layer, or the
bottom layer, at that layer's impedance geometry. Anything that does not fit is rolled back and
left to the autorouter, with the reason reported.
"""
from __future__ import annotations

import heapq
import math
import re

try:
    import pcbnew
    MM = pcbnew.FromMM
except ImportError:          # the geometry helpers are unit-tested without KiCad
    pcbnew = None
    MM = None
GRID = 0.1               # mm
SKEW_TOL = 0.15          # mm, D+/D- length difference allowed
ESCAPE_MM = 0.5          # mm kept free beyond an IC's pad tips for its other pins' fan-out
RETURN_VIA_MM = 2.0      # mm: farthest a layer change's ground (return current) via may be
DIRS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]


def mm(v: int) -> float:
    return pcbnew.ToMM(v)


def _unit(x: float, y: float) -> tuple[float, float]:
    n = math.hypot(x, y) or 1.0
    return x / n, y / n


def _snap(x: float, y: float) -> tuple[float, float]:
    """Nearest axis direction."""
    return ((1.0 if x > 0 else -1.0), 0.0) if abs(x) >= abs(y) else (0.0, (1.0 if y > 0 else -1.0))


XOVER_ROOM = 1.2         # mm the coupled run stops short of a via crossover


def _cut(path, L: float, at: int):
    """The polyline with length L taken off its start (at=0) or end (at=-1); None if too short."""
    pts = list(path) if at == -1 else list(reversed(path))
    if _length(pts) < L + 1.0:
        return None
    left = L
    while len(pts) > 1:
        a, b = pts[-2], pts[-1]
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        if seg > left + 1e-9:
            t = (seg - left) / seg
            pts[-1] = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            break
        left -= seg
        pts.pop()
    return pts if at == -1 else list(reversed(pts))


def _length(pts) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


def _dedupe(pts):
    out = []
    for q in pts:
        if not out or math.hypot(q[0] - out[-1][0], q[1] - out[-1][1]) > 1e-6:
            out.append(q)
    return out


MIN_SEG = 0.1
TAPPED = ("CAN", "RS485")      # pairs whose protection/termination parts are stubs, not in line      # mm; shorter pieces trip Freerouting 1.9 (and look like mistakes)


def _widen_chamfers(pts, need):
    """A 45-degree chamfer between two perpendicular axis-aligned pieces that is shorter than
    `need` collapses on the pair's inner line: move its ends back along the neighbours."""
    pts = [tuple(q) for q in pts]
    for k in range(1, len(pts) - 2):
        a, b, c, d = pts[k - 1], pts[k], pts[k + 1], pts[k + 2]
        bc = (c[0] - b[0], c[1] - b[1])
        if abs(abs(bc[0]) - abs(bc[1])) > 1e-3 or math.hypot(*bc) >= need:
            continue
        ab, cd = (b[0] - a[0], b[1] - a[1]), (d[0] - c[0], d[1] - c[1])
        if abs(ab[1]) < 1e-6 and abs(cd[0]) < 1e-6:
            C = (d[0], a[1])
        elif abs(ab[0]) < 1e-6 and abs(cd[1]) < 1e-6:
            C = (a[0], d[1])
        else:
            continue
        la, ld = math.hypot(a[0] - C[0], a[1] - C[1]), math.hypot(d[0] - C[0], d[1] - C[1])
        t = min(need / math.sqrt(2), la - MIN_SEG, ld - MIN_SEG)
        if t <= math.hypot(b[0] - C[0], b[1] - C[1]) + 1e-6:
            continue
        ua = ((a[0] - C[0]) / la, (a[1] - C[1]) / la)
        ud = ((d[0] - C[0]) / ld, (d[1] - C[1]) / ld)
        pts[k] = (C[0] + ua[0] * t, C[1] + ua[1] * t)
        pts[k + 1] = (C[0] + ud[0] * t, C[1] + ud[1] * t)
    return pts


def _clean(pts):
    """Drop interior points that leave a piece shorter than MIN_SEG (ends are kept)."""
    pts = _dedupe(pts)
    changed = True
    while changed and len(pts) > 2:
        changed = False
        for k in range(1, len(pts) - 1):
            a, b, c = pts[k - 1], pts[k], pts[k + 1]
            if math.hypot(b[0] - a[0], b[1] - a[1]) < MIN_SEG or math.hypot(c[0] - b[0], c[1] - b[1]) < MIN_SEG:
                del pts[k]
                changed = True
                break
    return pts


def _seg_point_dist(ax, ay, bx, by, px, py) -> float:
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(ax + t * dx - px, ay + t * dy - py)


def _box_point_dist(b, px, py) -> float:
    dx = max(b[0] - px, 0.0, px - b[2])
    dy = max(b[1] - py, 0.0, py - b[3])
    return math.hypot(dx, dy)


def _mate_key(net: str) -> str:
    """A net name without its P/N or +/- suffix: the two lines of one pair share it."""
    return re.sub(r"(_?[PN]|[+-])$", "", net)


def _seg_seg_dist(ax, ay, bx, by, cx, cy, dx, dy) -> float:
    """Distance between segments AB and CD (0 if they cross)."""
    def orient(px, py, qx, qy, rx, ry):
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)
    o1, o2 = orient(ax, ay, bx, by, cx, cy), orient(ax, ay, bx, by, dx, dy)
    o3, o4 = orient(cx, cy, dx, dy, ax, ay), orient(cx, cy, dx, dy, bx, by)
    if o1 * o2 < 0 and o3 * o4 < 0:
        return 0.0
    return min(_seg_point_dist(ax, ay, bx, by, cx, cy), _seg_point_dist(ax, ay, bx, by, dx, dy),
               _seg_point_dist(cx, cy, dx, dy, ax, ay), _seg_point_dist(cx, cy, dx, dy, bx, by))


def _box_seg_dist(b, ax, ay, bx, by) -> float:
    if _seg_point_dist(ax, ay, bx, by, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2) == 0:
        return 0.0
    n = max(2, int(math.hypot(bx - ax, by - ay) / 0.05))
    return min(_box_point_dist(b, ax + (bx - ax) * i / n, ay + (by - ay) * i / n) for i in range(n + 1))


def _offset(pts, off: float):
    """Polyline offset by `off` along the normal (-dy, dx) of each piece (mitred corners)."""
    out = []
    for i, (x, y) in enumerate(pts):
        ns = []
        if i > 0:
            dx, dy = _unit(x - pts[i - 1][0], y - pts[i - 1][1])
            ns.append((-dy, dx))
        if i < len(pts) - 1:
            dx, dy = _unit(pts[i + 1][0] - x, pts[i + 1][1] - y)
            ns.append((-dy, dx))
        if len(ns) == 1:
            nx, ny = ns[0]
        else:
            (ax, ay), (bx, by) = ns
            k = 1.0 + ax * bx + ay * by
            nx, ny = (ax + bx) / k, (ay + by) / k
        out.append((x + off * nx, y + off * ny))
    return out


AMPS = (0.3, 0.45, 0.6, 0.8, 1.0)
GAIN = 2 * (math.sqrt(2) - 1)           # length added per mm of 45-degree bump height


BGA_NECK_MM = 0.15          # pair tracks neck down to this between BGA balls


def _bump_dims(w: float, clr: float):
    return max(w + 0.1, 0.3), w + clr + 0.1, max(w, 0.25)    # flat top, space between bumps, end margin


def _bump_capacity(L: float, amp: float, w: float, clr: float) -> float:
    top, space, margin = _bump_dims(w, clr)
    n = int((L - 2 * margin + space) / (2 * amp + top + space))
    return max(0, n) * GAIN * amp


def _bumps(a, b, side: float, need: float, w: float, clr: float, amps=AMPS):
    """Polyline from a to b with 45-degree trapezoid bumps on `side` that add `need` mm."""
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    ux, uy = _unit(b[0] - a[0], b[1] - a[1])
    nx, ny = -uy * side, ux * side
    gain = GAIN
    top, space, margin = _bump_dims(w, clr)
    for amp in amps:
        n = math.ceil(need / (gain * amp) - 1e-9)
        pitch = 2 * amp + top + space
        if n * pitch - space + 2 * margin > L:
            continue
        amps = [amp] * (n - 1) + [need / gain - amp * (n - 1)]
        pts = [a]
        s = margin + (L - 2 * margin - (n * pitch - space)) / 2
        for h in amps:
            if h < 0.02:
                continue
            for d, o in ((s, 0), (s + h, h), (s + h + top, h), (s + 2 * h + top, 0)):
                pts.append((a[0] + ux * d + nx * o, a[1] + uy * d + ny * o))
            s += 2 * h + top + space
        pts.append(b)
        return _dedupe(pts)
    return None


class PairRouter:
    """`ctx` is board.py's fan-out state (shared lists, clearance checks)."""

    def __init__(self, ctx):
        self.c = ctx
        self.added: list = []          # board items of the pair being routed (for rollback)
        self.stub_ids: set[int] = set()       # connector breakout joins: not on the signal path

    # ------------------------------------------------------------------ board edits
    def track(self, net, pts, w, signal=True):
        for a, b in zip(pts, pts[1:]):
            t = self.c.add_track(net, a[0], a[1], b[0], b[1], w)
            self.added.append(("t", t, net, a, b, w))
            if not signal:
                self.stub_ids.add(id(t))

    def path_len(self, net) -> float:
        """Length of the net's signal path (breakout stubs of the connector left out)."""
        return sum(math.hypot(it[4][0] - it[3][0], it[4][1] - it[3][1]) for it in self.added
                   if it[0] in ("t", "b") and it[2] == net and id(it[1]) not in self.stub_ids)

    def via(self, net, pad_key, a, b, tw, vd, vdr):
        t = self.c.add_track(net, a[0], a[1], b[0], b[1], tw)
        self.added.append(("t", t, net, a, b, tw))
        v = pcbnew.PCB_VIA(self.c.board)
        v.SetPosition(pcbnew.VECTOR2I(MM(b[0]), MM(b[1])))
        v.SetWidth(MM(vd))
        v.SetDrill(MM(vdr))
        v.SetNet(self.c.nets[net])
        v.SetLocked(True)
        self.c.board.Add(v)
        self.c.vias.append((b[0], b[1], vd / 2, net))
        self.c.joins.pop()             # the fan-out list carries track + via as one item
        self.c.made.append({"net": net, "a": list(a), "b": list(b), "w": tw, "via": [vd, vdr], "pad": pad_key})
        self.c.pre_done.add(pad_key)
        self.added.append(("v", v, net, b, pad_key))

    def free_via(self, net, xy, vd, vdr):
        """A via on its own (crossover): saved with the fan-out so it survives the autorouter."""
        v = pcbnew.PCB_VIA(self.c.board)
        v.SetPosition(pcbnew.VECTOR2I(MM(xy[0]), MM(xy[1])))
        v.SetWidth(MM(vd))
        v.SetDrill(MM(vdr))
        v.SetNet(self.c.nets[net])
        v.SetLocked(True)
        self.c.board.Add(v)
        self.c.vias.append((xy[0], xy[1], vd / 2, net))
        key = f"xover-{net}-{xy[0]:.3f}-{xy[1]:.3f}"
        self.c.made.append({"net": net, "a": list(xy), "b": list(xy), "w": 0, "via": [vd, vdr], "alone": True,
                            "pad": key})
        self.added.append(("v", v, net, xy, key))

    def lsegs(self, layer: str) -> list:
        """Segments drawn on a layer other than F.Cu (B.Cu's list is the crossover list)."""
        if layer == "B.Cu":
            return self.c.bsegs
        if not hasattr(self.c, "lsegs"):
            self.c.lsegs = {}
        return self.c.lsegs.setdefault(layer, [])

    def bottom_track(self, net, a, b, w, layer: str = "B.Cu"):
        """A segment below the top layer (crossover, pair on an inner or the bottom layer): vias
        placed later keep clear of it (it is sampled into the via list, vias go through all layers)."""
        t = pcbnew.PCB_TRACK(self.c.board)
        t.SetStart(pcbnew.VECTOR2I(MM(a[0]), MM(a[1])))
        t.SetEnd(pcbnew.VECTOR2I(MM(b[0]), MM(b[1])))
        t.SetWidth(MM(w))
        t.SetLayer(self.c.board.GetLayerID(layer))
        t.SetNet(self.c.nets[net])
        t.SetLocked(True)
        self.c.board.Add(t)
        n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.1))
        samples = [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n, w / 2, net) for i in range(n + 1)]
        self.c.vias.extend(samples)
        for smp in samples:
            self.c.below[smp] = self.c.below.get(smp, 0) + 1
        self.lsegs(layer).append((a[0], a[1], b[0], b[1], w / 2, net))
        entry = {"net": net, "a": list(a), "b": list(b), "w": w, "layer": layer}
        self.c.joins.append(entry)
        self.added.append(("b", t, net, a, b, w, samples, entry))

    def bottom_clear(self, net, pts, w, layer: str = "B.Cu") -> bool:
        c = self.c
        lid = c.board.GetLayerID(layer)
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            for q in ((ax, ay), (bx, by)):
                if not (c.bx0 + w / 2 <= q[0] <= c.bx1 - w / 2 and c.by0 + w / 2 <= q[1] <= c.by1 - w / 2):
                    return False
            for v in c.vias:
                vx, vy, vr, n_ = v
                if n_ != net and v not in c.below and _seg_point_dist(ax, ay, bx, by, vx, vy) < vr + w / 2 + c.clr:
                    return False
            for pd, _fp, pb in c.pads:
                if pd.GetNetname() != net and pd.IsOnLayer(lid) and _box_seg_dist(pb, ax, ay, bx, by) < w / 2 + c.clr:
                    return False
            for a_, b_, cc, d_, hw, n_ in self.lsegs(layer):
                if n_ != net and _seg_seg_dist(ax, ay, bx, by, a_, b_, cc, d_) < hw + w / 2 + c.clr:
                    return False
            n = max(1, int(math.hypot(bx - ax, by - ay) / 0.1))
            if any(c.in_rule_area(ax + (bx - ax) * i / n, ay + (by - ay) * i / n, w / 2 + 0.02) for i in range(n + 1)):
                return False
        return True

    def l_hop(self, net, a, b, w, layer, da=None, db=None) -> bool:
        """A short join on a lower layer: straight, L-shaped or 45 degrees, if it is clear."""
        for pts in self.hop_candidates(a, b, da, db):
            if self.bottom_clear(net, pts, w, layer):
                for q0, q1 in zip(pts, pts[1:]):
                    self.bottom_track(net, q0, q1, w, layer)
                return True
        return False

    # ------------------------------------------------------------------ pair on another layer
    def drop_vias(self, T, P, N, half, vd, vdr, gnd):
        """A via for each line in front of a surface-mount terminal (pins' order kept, so the top
        layer hops do not cross) and a ground via beside them for the return current. Returns
        {net: via xy} or None."""
        c = self.c
        (dx, dy) = T["dir"]
        px, py = -dy, dx
        m = ((T["P"][0] + T["N"][0]) / 2, (T["P"][1] + T["N"][1]) / 2)
        sp = 1.0 if (T["P"][0] - m[0]) * px + (T["P"][1] - m[1]) * py >= 0 else -1.0
        # beyond the pins' escape zone: the pad tips plus room for the neighbours' fan-out
        tip = max((mm(pd.GetBoundingBox().GetWidth()) * abs(dx) + mm(pd.GetBoundingBox().GetHeight()) * abs(dy)) / 2
                  for pd in T["pads"])
        for k in range(14):
            d = tip + ESCAPE_MM + vd / 2 + 0.25 * k
            cx, cy = m[0] + dx * d, m[1] + dy * d
            pos = {P: (cx + sp * px * half, cy + sp * py * half), N: (cx - sp * px * half, cy - sp * py * half)}
            mark = len(self.added)
            ok = True
            stage = "via"
            for net in (P, N):
                x, y = pos[net]
                if not self.via_ok(x, y, vd / 2, net, None, T["w"], x, y):
                    ok = False
                    break
                self.free_via(net, (x, y), vd, vdr)
            if ok:
                stage = "hop"
                ok = all(self.hop(net, T[{P: "P", N: "N"}[net]], pos[net], T["w"], T["dir"], None) for net in (P, N))
                if ok:
                    stage = "gnd"
            self.vdebug = getattr(self, "vdebug", [])
            self.vdebug.append((T["ref"], round(d, 2), stage))
            if ok and gnd:
                # a ground via for the return current: beside the pair first, then on a ring up to
                # RETURN_VIA_MM around it, never ahead where the lines run on the other layer.
                # First just outside the pair's pour keepback (board.py: max(0.5, 3 x gap) beside
                # each track), where the outer ground pours reach it as well as the planes
                g_ok = False
                kb = half + self.pair["w"] / 2 + max(0.5, 3 * self.pair["gap"]) + vd / 2 + c.clr
                radii = [r for r in (kb, kb + 0.25, 1.5, RETURN_VIA_MM) if r <= RETURN_VIA_MM] + \
                    [half + vd + c.clr + 0.05 + e for e in (0.0, 0.2, 0.4)]
                for r in radii:
                    for k in sorted(range(16), key=lambda k: abs(abs(k - 8) - 4)):
                        ang = math.pi * k / 8
                        ux, uy = math.cos(ang) * dx - math.sin(ang) * dy, math.sin(ang) * dx + math.cos(ang) * dy
                        if ux > 0.5:           # the forward sector: the pair's own lines
                            continue
                        x, y = cx + ux * r, cy + uy * r
                        if self.via_ok(x, y, vd / 2, gnd, None, T["w"], x, y):
                            self.free_via(gnd, (x, y), vd, vdr)
                            g_ok = True
                            break
                    if g_ok:
                        break
                ok = g_ok
            if ok:
                return pos
            while len(self.added) > mark:
                self.remove(self.added.pop())
        return None

    @staticmethod
    def _rise_spots(e, away, out, vd):
        """Where the crossing line's via may go: at its end, or a little ahead and away from
        the partner line (a via beside it would not keep its clearance)."""
        spots = [e]
        for d in (0.3, 0.5, 0.7, 0.9, 1.2):
            for ax, ay in (away, _unit(away[0] + out[0], away[1] + out[1]), out):
                spots.append((round(e[0] + ax * d, 3), round(e[1] + ay * d, 3)))
        return spots

    def layer_route(self, T1, T2, P, N):
        """The top layer has no room: the pair drops through vias (one per line, a ground via
        beside them) to an inner signal layer, or the bottom layer, runs coupled there at that
        layer's impedance geometry, and comes back up. A through-hole terminal needs no vias; if
        the pins' order differs between the ends, one line comes up there through a via and
        crosses over the other on the top layer. Returns None or an error."""
        c = self.c
        rules = c.rules
        vd, vdr = max(rules["min_via"], 0.45), max(rules["min_drill"], 0.2)
        gnd = next((n for n in ("GND", "/GND") if n in c.nets), None)
        geo = self.pair.get("layers", {}) or {}
        order = [ln for ln in geo if ln not in ("F.Cu", "B.Cu") and geo[ln]] + (["B.Cu"] if geo.get("B.Cu") else [])
        pth = {id(T): all(pd.GetAttribute() == pcbnew.PAD_ATTRIB_PTH for pd in T["pads"]) for T in (T1, T2)}
        err = "no other signal layer for the pair"
        for L in order:
            w, g = geo[L]["w"], geo[L]["gap"]
            off = (g + w) / 2
            half = max(off, (vd + c.clr + 0.05) / 2)
            mark = len(self.added)
            vias = {}
            for T in (T1, T2):
                if not pth[id(T)]:
                    vias[id(T)] = self.drop_vias(T, P, N, half, vd, vdr, gnd)
                    if vias[id(T)] is None:
                        err = f"no room for the vias to {L} at {T['ref']}"
                        self.debug = {"vias": getattr(self, "vdebug", [])[-14:]}
                        break
            else:
                err = self._layer_run(T1, T2, P, N, L, w, g, vias, pth, vd, vdr)
                if err is None:
                    self.layer = L
                    return None
            while len(self.added) > mark:
                self.remove(self.added.pop())
        return err

    def _layer_run(self, T1, T2, P, N, L, w, g, vias, pth, vd, vdr):
        c = self.c
        off = (g + w) / 2

        def centre(T):
            v = vias.get(id(T))
            a, b = (v[P], v[N]) if v else (T["P"], T["N"])
            return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), a, b
        (m1, a1p, a1n), (m2, a2p, a2n) = centre(T1), centre(T2)
        R = g / 2 + w + c.clr + 0.02
        err = None
        for bend in (1.0, 6.0):
            err = self._layer_try(T1, T2, P, N, L, w, g, m1, m2, a1p, a1n, a2p, a2n, pth, vd, vdr, R, off, bend)
            if err is None or "corners too tight" not in err:
                return err
        return err

    def _layer_try(self, T1, T2, P, N, L, w, g, m1, m2, a1p, a1n, a2p, a2n, pth, vd, vdr, R, off, bend):
        path = self.grid_route(m1, m2, T1["dir"], T2["dir"], R, (P, N), layer=L, bend=bend)
        if path is None or len(path) < 2:
            return f"no room for the pair on {L} between {T1['ref']} and {T2['ref']}"
        path = _clean(path)
        stub = 2 * off + MIN_SEG           # end steps shorter than the pair is wide: the joins reach past them
        while len(path) > 2 and math.hypot(path[1][0] - path[0][0], path[1][1] - path[0][1]) < stub:
            path.pop(0)
        while len(path) > 2 and math.hypot(path[-1][0] - path[-2][0], path[-1][1] - path[-2][1]) < stub:
            path.pop()
        path = _widen_chamfers(path, 2 * off * math.tan(math.pi / 8) + MIN_SEG + 0.02)

        def side(a_p, a_n, heading):
            v = (a_p[0] - a_n[0], a_p[1] - a_n[1])
            return 1.0 if v[0] * -heading[1] + v[1] * heading[0] >= 0 else -1.0
        h0 = _unit(path[1][0] - path[0][0], path[1][1] - path[0][1])
        h1 = _unit(path[-1][0] - path[-2][0], path[-1][1] - path[-2][1])
        s1, s2 = side(a1p, a1n, T1["dir"]), side(a2p, a2n, (-T2["dir"][0], -T2["dir"][1]))
        swap_at = None
        if s1 != s2:
            swap_at = -1 if pth[id(T2)] else (0 if pth[id(T1)] else None)
            if swap_at is None:
                return f"the pair's order differs between {T1['ref']} and {T2['ref']} and neither end is through-hole"
            path = _cut(path, XOVER_ROOM, swap_at)
            if path is None:
                return f"no room for the crossover on {L}"
        sd = s1 if swap_at != 0 else s2
        lines = {P: _clean(_offset(path, sd * off)), N: _clean(_offset(path, -sd * off))}
        if len(lines[P]) != len(lines[N]):
            path = _clean(path)
            lines = {P: _clean(_offset(path, sd * off)), N: _clean(_offset(path, -sd * off))}
            if len(lines[P]) != len(lines[N]):
                r3 = lambda q: [round(q[0], 2), round(q[1], 2)]
                self.debug = {"layer": L, "path": [r3(q) for q in path], "P": [r3(q) for q in lines[P]],
                              "N": [r3(q) for q in lines[N]], "off": round(off, 3)}
                return f"pair corners too tight on {L}"
        if not all(self.bottom_clear(net, pts, w, L) for net, pts in lines.items()):
            return f"pair tracks too close to other copper on {L}"
        for net, pts in lines.items():
            for q0, q1 in zip(pts, pts[1:]):
                self.bottom_track(net, q0, q1, w, L)
        run = {P: lines[P], N: lines[N], "layer": L}
        ends = {0: (T1, a1p, a1n, h0, (-h0[0], -h0[1])), -1: (T2, a2p, a2n, h1, h1)}
        for at, (T, ap, an, hd, out) in ends.items():
            tgt = {P: ap, N: an}
            if at == swap_at:
                # one line on to its through-hole pin on this layer, the other up through a via
                # and across it on the top layer
                done = False
                for stay, rise in ((P, N), (N, P)):
                    m = len(self.added)
                    e_s, e_r = lines[stay][at], lines[rise][at]
                    if self.l_hop(stay, e_s, tgt[stay], w, L, out, None):
                        away = _unit(e_r[0] - e_s[0], e_r[1] - e_s[1])
                        for v in self._rise_spots(e_r, away, out, vd):
                            m2 = len(self.added)
                            if self.via_ok(v[0], v[1], vd / 2, rise, None, T["w"], v[0], v[1], own_net_ok=True) \
                                    and (v == e_r or self.l_hop(rise, e_r, v, w, L)):
                                self.free_via(rise, v, vd, vdr)
                                if self.hop(rise, v, tgt[rise], T["w"], None, None):
                                    done = True
                                    break
                            while len(self.added) > m2:
                                self.remove(self.added.pop())
                    if done:
                        break
                    while len(self.added) > m:
                        self.remove(self.added.pop())
                if not done:
                    return f"no room for the crossover at {T['ref']}"
                self.crossovers += 1
                continue
            for net in (P, N):
                if not self.l_hop(net, lines[net][at], tgt[net], w, L, out, None):
                    return f"no room to join the pair on {L} at {T['ref']}"
        self.coupled.append(run)
        return None

    def crossover(self, X, end, pin_pad, pin, out_dir, back, away, w) -> bool:
        """Line X ends at `end`, but its pin is on the far side of the partner line: via beside
        the line, B.Cu under the partner, via beside the pin, short stub to the pin."""
        rules = self.c.rules
        vd, vdr = max(rules["min_via"], 0.45), max(rules["min_drill"], 0.2)
        r = vd / 2
        pb = next(b for pd, _f, b in self.c.pads if self.key(pd) == self.key(pin_pad))
        half = (pb[2] - pb[0]) / 2 if out_dir[0] else (pb[3] - pb[1]) / 2
        lat = (-out_dir[1], out_dir[0])
        va = []
        for k in (0.35, 0.5, 0.7, 0.9):
            for m in (0.0, 0.3, 0.6, 1.0):
                x, y = end[0] + away[0] * k + back[0] * m, end[1] + away[1] * k + back[1] * m
                if self.via_ok(x, y, r, X, None, w, end[0], end[1]):
                    va.append((x, y))
        tht = pin_pad.IsOnLayer(pcbnew.B_Cu)      # a through-hole pin is on B.Cu already
        vb = [tuple(pin)] if tht else []
        for extra in (() if tht else (0.05, 0.2, 0.4, 0.7)):
            for l in (0.0, 0.3, -0.3, 0.6, -0.6):
                d = half + self.c.clr + r + extra
                x, y = pin[0] + out_dir[0] * d + lat[0] * l, pin[1] + out_dir[1] * d + lat[1] * l
                if self.via_ok(x, y, r, X, self.key(pin_pad), w, pin[0], pin[1]):
                    vb.append((x, y))
        best = None
        for a in va:
            for b in vb:
                if not tht and math.hypot(b[0] - a[0], b[1] - a[1]) < vd + self.c.clr:
                    continue
                for pts in ([a, b], [a, (a[0], b[1]), b], [a, (b[0], a[1]), b]):
                    L = _length(pts)
                    if (best is None or L < best[0]) and self.bottom_clear(X, pts, w):
                        best = (L, a, b, pts)
        self.xdebug.append({"net": X, "end": [round(end[0], 2), round(end[1], 2)], "pin": [round(pin[0], 2), round(pin[1], 2)],
                            "va": len(va), "vb": len(vb), "path": best is not None})
        if best is None:
            return False
        _L, a, b, pts = best
        self.track(X, [end, a], w)
        self.free_via(X, a, vd, vdr)
        for q, r2 in zip(pts, pts[1:]):
            self.bottom_track(X, q, r2, w)
        if not tht:
            self.free_via(X, b, vd, vdr)
            self.track(X, [b, pin], w)
        return True

    def remove(self, item) -> None:
        kind, obj = item[0], item[1]
        self.c.board.Remove(obj)
        self.c.keep.append(obj)
        if kind == "b":
            _k, _o, net, a, b, w, samples, entry = item
            for smp in samples:
                if smp in self.c.vias:
                    self.c.vias.remove(smp)
                k = self.c.below.get(smp, 0) - 1
                if k > 0:
                    self.c.below[smp] = k
                else:
                    self.c.below.pop(smp, None)
            key = (a[0], a[1], b[0], b[1], w / 2, net)
            lst = self.lsegs(entry.get("layer", "B.Cu"))
            if key in lst:
                lst.remove(key)
            if entry in self.c.joins:
                self.c.joins.remove(entry)
            return
        if kind == "t":
            _k, _o, net, a, b, w = item
            for lst, key in ((self.c.segs, (a[0], a[1], b[0], b[1], w / 2)),
                             (self.c.segs_n, (a[0], a[1], b[0], b[1], w / 2, net))):
                if key in lst:
                    lst.remove(key)
            j = {"net": net, "a": [a[0], a[1]], "b": [b[0], b[1]], "w": w}
            if j in self.c.joins:
                self.c.joins.remove(j)
        else:
            _k, _o, net, b, pad_key = item
            self.c.vias[:] = [v for v in self.c.vias if not (v[0] == b[0] and v[1] == b[1] and v[3] == net)]
            self.c.made[:] = [m for m in self.c.made if m.get("pad") != pad_key]
            self.c.pre_done.discard(pad_key)

    def rollback(self) -> None:
        for item in reversed(self.added):
            self.remove(item)
        self.added.clear()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def is_pth(T) -> bool:
        return bool(T.get("pads")) and all(pd.GetAttribute() == pcbnew.PAD_ATTRIB_PTH for pd in T["pads"])

    def pads(self, net):
        return [(pd, fp, pb) for pd, fp, pb in self.c.pads if pd.GetNetname() == net and pd.IsOnLayer(pcbnew.F_Cu)]

    @staticmethod
    def key(pd) -> tuple:
        """SWIG hands out a new wrapper per call: compare pads by owner, number and position."""
        return (pd.GetParentFootprint().GetReference(), pd.GetNumber(), pd.GetPosition().x, pd.GetPosition().y)

    @staticmethod
    def pos(pd):
        return mm(pd.GetPosition().x), mm(pd.GetPosition().y)

    @staticmethod
    def short_side(pb):
        return min(pb[2] - pb[0], pb[3] - pb[1])

    def via_ok(self, x, y, r, net, own_pad, tw, sx, sy, own_net_ok: bool = False) -> bool:
        c = self.c
        if not (c.bx0 + r <= x <= c.bx1 - r and c.by0 + r <= y <= c.by1 - r):
            return False
        for o, ofp, ob in c.pads:
            if own_pad is not None and self.key(o) == own_pad:
                continue
            same = o.GetNetname() == net
            if _box_point_dist(ob, x, y) < r + (0.1 if same else c.clr):
                return False
        if any(math.hypot(x - vx, y - vy) < r + vr + c.clr for vx, vy, vr, n_ in c.vias
               if not (own_net_ok and n_ == net)):
            return False
        if any(n_ != net and _seg_point_dist(a, b, cc, d, x, y) < r + hw + c.clr for a, b, cc, d, hw, n_ in c.segs_n):
            return False
        if c.in_rule_area(x, y, r + 0.02, "v") or not c.path_clear(net, [(sx, sy), (x, y)], [tw]):
            return False
        return True

    def escape_vias(self, fp, p_pad, n_pad, out_dir) -> bool:
        """Pads of other nets between the two lines of a flow-through part get a via first:
        under the part's body if there is room, else outward."""
        (px, py), (qx, qy) = self.pos(p_pad), self.pos(n_pad)
        L = math.hypot(qx - px, qy - py)
        ux, uy = _unit(qx - px, qy - py)
        fcx, fcy = self.pos(fp)
        rules = self.c.rules
        sizes = [(max(rules["min_via"], 0.45), max(rules["min_drill"], 0.2)), (rules["via_diameter"], rules["via_drill"])]
        for o in fp.Pads():
            if self.key(o) in (self.key(p_pad), self.key(n_pad)) or not o.GetNetname() or not o.IsOnLayer(pcbnew.F_Cu):
                continue
            ox, oy = self.pos(o)
            t = (ox - px) * ux + (oy - py) * uy
            if not (0.1 * L < t < 0.9 * L) or abs((ox - px) * -uy + (oy - py) * ux) > 0.4 * L:
                continue
            key = f"{fp.GetReference()}-{o.GetNumber()}"
            if key in self.c.pre_done:
                continue
            ob = None
            for pd, _f, pb in self.c.pads:
                if self.key(pd) == self.key(o):
                    ob = pb
            tw = max(rules["min_track"], min(rules["track"], self.short_side(ob) * 0.9))
            placed = False
            inward = _snap(fcx - ox, fcy - oy) if math.hypot(fcx - ox, fcy - oy) > 0.05 else (-out_dir[0], -out_dir[1])
            for dx, dy in (inward, out_dir):
                half = (ob[2] - ob[0]) / 2 if dx else (ob[3] - ob[1]) / 2
                for vd, vdr in sizes:
                    for extra in (0.0, 0.1, 0.2, 0.35, 0.5):
                        dist = half + self.c.clr + vd / 2 + extra
                        x, y = ox + dx * dist, oy + dy * dist
                        if self.via_ok(x, y, vd / 2, o.GetNetname(), self.key(o), tw, ox, oy):
                            self.via(o.GetNetname(), key, (ox, oy), (x, y), tw, vd, vdr)
                            placed = True
                            break
                    if placed:
                        break
                if placed:
                    break
            if not placed:
                return False
        return True

    def hop_candidates(self, a, b, da=None, db=None):
        """Paths a -> b: straight, two L shapes, 45-degree + straight, optional end stubs."""
        out = []
        stubs = [(0.0, 0.0)] + [(s, s) for s in (0.3, 0.6, 1.0)]
        for sa, sb in stubs:
            a2 = (a[0] + da[0] * sa, a[1] + da[1] * sa) if da and sa else a
            b2 = (b[0] + db[0] * sb, b[1] + db[1] * sb) if db and sb else b
            dx, dy = b2[0] - a2[0], b2[1] - a2[1]
            sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
            mids = [[], [(a2[0], b2[1])], [(b2[0], a2[1])]]
            if abs(dx) < abs(dy):
                mids += [[(a2[0], b2[1] - sy * abs(dx))], [(b2[0], a2[1] + sy * abs(dx))]]
            else:
                mids += [[(b2[0] - sx * abs(dy), a2[1])], [(a2[0] + sx * abs(dy), b2[1])]]
            for m in mids:
                out.append(_clean([a] + ([a2] if a2 != a else []) + m + ([b2] if b2 != b else []) + [b]))
        def odd_angles(p):          # segments that are neither straight nor 45 degrees
            n = 0
            for q, r in zip(p, p[1:]):
                dx, dy = abs(r[0] - q[0]), abs(r[1] - q[1])
                if dx > 1e-6 and dy > 1e-6 and abs(dx - dy) > 0.02 * max(dx, dy):
                    n += 1
            return n
        return sorted(out, key=lambda p: (_length(p) + 0.05 * len(p) + 0.6 * odd_angles(p)))

    def hop(self, net, a, b, w, da=None, db=None) -> bool:
        for pts in self.hop_candidates(a, b, da, db):
            if self.c.path_clear(net, pts, [w] * (len(pts) - 1)):
                self.track(net, pts, w)
                return True
        # into a ball grid: neck down between the balls (the local BGA clearance applies there)
        boxes = getattr(self.c, "bga_boxes", [])
        nw = max(self.c.rules["min_track"], BGA_NECK_MM)
        if nw < w and any(_box_point_dist(cy, *q) <= 0 for cy in boxes for q in (a, b)):
            for pts in self.hop_candidates(a, b, da, db):
                if self.c.path_clear(net, pts, [nw] * (len(pts) - 1)):
                    self.track(net, pts, nw)
                    return True
        # grid search for the single track, then join its ends to a and b
        path = self.grid_route(a, b, da, db, w / 2 + self.c.clr + 0.01, (net,), skip=(net,))
        if not path:
            return False
        pts = _clean([a] + path + [b])
        if self.c.path_clear(net, pts, [w] * (len(pts) - 1)):
            self.track(net, pts, w)
            return True
        return False

    # ------------------------------------------------------------------ grid search
    def grid_route(self, S, E, d0, d1, R, nets, skip=(), escape=0.0, bend=1.0, layer: str = "F.Cu"):
        """Octilinear grid search with bend costs. `escape` > 0: cells within that distance of
        another net's pad cost 5x, so the route leaves room for the pins to escape."""
        c = self.c
        x0 = max(c.bx0, min(S[0], E[0]) - 8)
        y0 = max(c.by0, min(S[1], E[1]) - 8)
        x1 = min(c.bx1, max(S[0], E[0]) + 8)
        y1 = min(c.by1, max(S[1], E[1]) + 8)
        nx, ny = int((x1 - x0) / GRID) + 1, int((y1 - y0) / GRID) + 1
        blocked = bytearray(nx * ny)

        def mark_box(b, d):
            i0, i1 = max(0, int((b[0] - d - x0) / GRID)), min(nx - 1, int((b[2] + d - x0) / GRID) + 1)
            j0, j1 = max(0, int((b[1] - d - y0) / GRID)), min(ny - 1, int((b[3] + d - y0) / GRID) + 1)
            for j in range(j0, j1 + 1):
                y = y0 + j * GRID
                row = j * nx
                for i in range(i0, i1 + 1):
                    if _box_point_dist(b, x0 + i * GRID, y) < d:
                        blocked[row + i] = 1

        def mark_seg(a, b, cc, dd, d):
            i0, i1 = max(0, int((min(a, cc) - d - x0) / GRID)), min(nx - 1, int((max(a, cc) + d - x0) / GRID) + 1)
            j0, j1 = max(0, int((min(b, dd) - d - y0) / GRID)), min(ny - 1, int((max(b, dd) + d - y0) / GRID) + 1)
            for j in range(j0, j1 + 1):
                y = y0 + j * GRID
                row = j * nx
                for i in range(i0, i1 + 1):
                    if _seg_point_dist(a, b, cc, dd, x0 + i * GRID, y) < d:
                        blocked[row + i] = 1

        soft = bytearray(nx * ny)
        if escape > 0:
            for pd, _fp, pb in c.pads:
                if pd.GetNetname() and pd.GetNetname() not in nets:
                    d = R + escape
                    i0, i1 = max(0, int((pb[0] - d - x0) / GRID)), min(nx - 1, int((pb[2] + d - x0) / GRID) + 1)
                    j0, j1 = max(0, int((pb[1] - d - y0) / GRID)), min(ny - 1, int((pb[3] + d - y0) / GRID) + 1)
                    for j in range(j0, j1 + 1):
                        for i in range(i0, i1 + 1):
                            if _box_point_dist(pb, x0 + i * GRID, y0 + j * GRID) < d:
                                soft[j * nx + i] = 1
        lid = c.board.GetLayerID(layer)
        for pd, _fp, pb in c.pads:
            if pd.GetNetname() not in skip and (layer == "F.Cu" or pd.IsOnLayer(lid)):
                mark_box(pb, R)
        for a, b, cc, dd, hw, n_ in (c.segs_n if layer == "F.Cu" else self.lsegs(layer)):
            if n_ not in skip:
                mark_seg(a, b, cc, dd, hw + R)
        for v in c.vias:
            if v[3] not in skip and v not in c.below:      # samples of lower-layer tracks: not on this layer
                mark_box((v[0], v[1], v[0], v[1]), v[2] + R)
        for z in c.track_areas:
            mark_box(z, R)
        edge = R - c.clr + c.edge
        for j in range(ny):
            for i in range(nx):
                x, y = x0 + i * GRID, y0 + j * GRID
                if x < c.x0 + edge or x > c.x0 + c.w - edge or y < c.y0 + edge or y > c.y0 + c.h - edge:
                    blocked[j * nx + i] = 1

        def cell(p):
            return int(round((p[0] - x0) / GRID)), int(round((p[1] - y0) / GRID))

        def free(i, j):
            return 0 <= i < nx and 0 <= j < ny and not blocked[j * nx + i]

        # push the ends out of the parts until they are on free cells
        ends = []
        for P, d in ((S, d0), (E, d1)):
            if d is None:
                i, j = cell(P)
                cand = sorted(((abs(a) + abs(b), i + a, j + b) for a in range(-6, 7) for b in range(-6, 7)
                               if free(i + a, j + b)))
                if not cand:
                    return None
                ends.append(cand[0][1:])
                continue
            for k in range(0, 60):
                q = (P[0] + d[0] * k * GRID, P[1] + d[1] * k * GRID)
                i, j = cell(q)
                if free(i, j):
                    ends.append((i, j))
                    break
            else:
                return None
        (si, sj), (ei, ej) = ends

        def dir_index(d):
            sx = 0 if abs(d[0]) < 0.38 else (1 if d[0] > 0 else -1)
            sy = 0 if abs(d[1]) < 0.38 else (1 if d[1] > 0 else -1)
            return DIRS.index((sx, sy)) if (sx, sy) != (0, 0) else 0
        dstart = dir_index(d0) if d0 is not None else 0
        dgoal = dir_index((-d1[0], -d1[1])) if d1 is not None else None
        turn = [0.0, 0.15 * bend, 0.8 * bend, 9.0, 99.0]

        def h(i, j):
            dx, dy = abs(i - ei), abs(j - ej)
            return GRID * (max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy))

        start = (si, sj, dstart)
        best = {start: 0.0}
        prev = {}
        heap = [(h(si, sj), 0.0, start)]
        goal = None
        while heap:
            _f, g, st = heapq.heappop(heap)
            if g > best.get(st, 1e18) + 1e-9:
                continue
            i, j, d = st
            if (i, j) == (ei, ej):
                goal = st
                break
            for nd in range(8):
                diff = min((nd - d) % 8, (d - nd) % 8)
                if diff >= 3:
                    continue
                di, dj = DIRS[nd]
                ni, nj = i + di, j + dj
                if not free(ni, nj):
                    continue
                if di and dj and not (free(i + di, j) and free(i, j + dj)):
                    continue
                cost = g + GRID * (math.sqrt(2) if di and dj else 1.0) * (5.0 if soft[nj * nx + ni] else 1.0) + turn[diff]
                if (ni, nj) == (ei, ej) and dgoal is not None:
                    cost += turn[min((dgoal - nd) % 8, (nd - dgoal) % 8)]
                ns = (ni, nj, nd)
                if cost < best.get(ns, 1e18) - 1e-9:
                    best[ns] = cost
                    prev[ns] = st
                    heapq.heappush(heap, (cost + h(ni, nj), cost, ns))
            if len(best) > 1_500_000:
                break
        if goal is None:
            return None
        cells = [goal]
        while cells[-1] in prev:
            cells.append(prev[cells[-1]])
        cells.reverse()
        pts = [(x0 + i * GRID, y0 + j * GRID) for i, j, _d in cells]
        # keep corners only
        out = [pts[0]]
        for k in range(1, len(pts) - 1):
            ax, ay = pts[k][0] - out[-1][0], pts[k][1] - out[-1][1]
            bx, by = pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]
            if abs(ax * by - ay * bx) > 1e-9:
                out.append(pts[k])
        out.append(pts[-1])
        return out

    # ------------------------------------------------------------------ pieces
    def breakout(self, ref, pp, nn, w, hint=None):
        """USB-C style: P, N, P, N (or N, P, N, P) in a row. Returns the exit terminal."""
        four = [(self.pos(pd), pd, pb, "p") for pd, _f, pb in pp] + [(self.pos(pd), pd, pb, "n") for pd, _f, pb in nn]
        xs = [q[0][0] for q in four]
        ys = [q[0][1] for q in four]
        along_x = (max(xs) - min(xs)) >= (max(ys) - min(ys))
        four.sort(key=lambda q: q[0][0] if along_x else q[0][1])
        seq = [q[3] for q in four]
        if seq not in (["p", "n", "p", "n"], ["n", "p", "n", "p"]):
            return None
        cx, cy = (self.c.x0 + self.c.w / 2, self.c.y0 + self.c.h / 2)
        mx, my = sum(xs) / 4, sum(ys) / 4
        inward = _snap(0, cy - my) if along_x else _snap(cx - mx, 0)
        if along_x and inward[1] == 0 or not along_x and inward[0] == 0:
            return None
        bw = max(self.c.rules["min_track"], min(w, min(self.short_side(q[2]) for q in four) * 0.75))
        sign = inward[1] if along_x else inward[0]

        def lat(q):          # coordinate along the row
            return q[0][0] if along_x else q[0][1]

        def depth_edge(q, toward):   # pad end, along the inward axis
            pb = q[2]
            if along_x:
                return pb[3] if toward > 0 else pb[1]
            return pb[2] if toward > 0 else pb[0]

        def pt(l, d):
            return (l, d) if along_x else (d, l)

        gap = self.c.clr + bw / 2 + 0.03
        options = []
        for variant in (0, 1):
            # variant 0: the net of the first pad joins on the edge side, exits from pad 0;
            # variant 1: mirrored, the net of the last pad joins on the edge side, exits from pad 3
            order = four if variant == 0 else four[::-1]
            a0, b1, a2, b3 = order
            out_edge = min(depth_edge(q, -sign) * sign for q in four) * sign - sign * gap
            in_edge = max(depth_edge(q, sign) * sign for q in four) * sign + sign * gap
            # tracks start at pad centres: an end exactly on a pad edge trips Freerouting 1.9
            edge_join = [a0[0], pt(lat(a0), out_edge), pt(lat(a2), out_edge), a2[0]]
            in_join = [b1[0], pt(lat(b1), in_edge), pt(lat(b3), in_edge), b3[0]]
            na, nb = a0[3], b1[3]
            net = {"p": self.pair["p"], "n": self.pair["n"]}
            if not (self.c.path_clear(net[na], edge_join, [bw] * 3) and self.c.path_clear(net[nb], in_join, [bw] * 3)):
                continue
            ex = {na: a0[0], nb: pt(lat(b1), in_edge)}       # a leaves from its pad, b from its join
            # prefer the variant whose exits are equally far from the next part's pins (less skew)
            score = 0.0
            if hint:
                score = abs(math.hypot(ex["p"][0] - hint["p"][0], ex["p"][1] - hint["p"][1]) -
                            math.hypot(ex["n"][0] - hint["n"][0], ex["n"][1] - hint["n"][1]))
            options.append((score, variant, net[na], edge_join, net[nb], in_join, ex))
        if not options:
            return None
        _s, _v, net_a, edge_join, net_b, in_join, ex = min(options, key=lambda o: (o[0], o[1]))
        self.track(net_a, edge_join, bw, signal=False)
        self.track(net_b, in_join, bw, signal=False)
        return {"P": ex["p"], "N": ex["n"], "dir": inward, "w": bw, "ref": ref}

    def bga_escape(self, ref, pp, nn, w):
        """Both balls of the pair out of a ball grid on top, towards the nearest package edge:
        a ball on the outer row straight out, a ball one row in diagonally into the channel
        between two outer balls, then out; both necked down to BGA_NECK_MM under the package
        (the local BGA clearance applies there). Returns the terminal at the package edge."""
        info = self.c.bga[ref]
        p_, box, balls = info["pitch"], info["box"], info["balls"]
        (ppd, _f1, _b1), (npd, _f2, _b2) = pp, nn
        a, b = self.pos(ppd), self.pos(npd)
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        nw = max(self.c.rules["min_track"], BGA_NECK_MM)
        margin = 0.1
        # direction -> (ball extent, courtyard edge) measured along it
        dirs = {(1, 0): (balls[2], box[2]), (-1, 0): (-balls[0], -box[0]),
                (0, 1): (balls[3], box[3]), (0, -1): (-balls[1], -box[1])}
        g = self.pair["gap"]
        for d in sorted(dirs, key=lambda d: dirs[d][1] - (mid[0] * d[0] + mid[1] * d[1])):
            ext, edge_ = dirs[d]
            lat_ax = (-d[1], d[0])
            out = edge_ + margin

            def pt(al, la):
                return (d[0] * al + lat_ax[0] * la, d[1] * al + lat_ax[1] * la)

            def cands(c):
                al, la = c[0] * d[0] + c[1] * d[1], c[0] * lat_ax[0] + c[1] * lat_ax[1]
                k = round((ext - al) / p_)
                res = [[c, pt(out, la)]]
                if k == 1:
                    res += [[c, pt(al + p_ / 2, la + t * p_ / 2), pt(out, la + t * p_ / 2)] for t in (1, -1)]
                elif k > 1:
                    return []
                return res
            ca, cb = cands(a), cands(b)
            if not ca or not cb:
                continue
            combos = []
            for pa in ca:
                for pb in cb:
                    la = pa[-1][0] * lat_ax[0] + pa[-1][1] * lat_ax[1]
                    lb = pb[-1][0] * lat_ax[0] + pb[-1][1] * lat_ax[1]
                    s_ = abs(la - lb)
                    tw = min(w, s_ - self.c.clr - 0.01)
                    if tw < self.c.rules["min_track"]:
                        continue
                    combos.append((abs(s_ - (g + w)) + 0.1 * (_length(pa) + _length(pb)), pa, pb, tw))
            for _sc, pa, pb, tw in sorted(combos, key=lambda c: c[0]):
                mark = len(self.added)
                if not self.c.path_clear(self.pair["p"], pa, [nw] * (len(pa) - 1)):
                    continue
                self.track(self.pair["p"], pa, nw)
                if self.c.path_clear(self.pair["n"], pb, [nw] * (len(pb) - 1)):
                    self.track(self.pair["n"], pb, nw)
                    return {"P": pa[-1], "N": pb[-1], "dir": d, "w": tw, "ref": ref, "pads": (ppd, npd),
                            "fp": ppd.GetParentFootprint(), "bga": True}
                while len(self.added) > mark:
                    self.remove(self.added.pop())
        return None

    def connect(self, T1, T2) -> str | None:
        """Route between two terminals; returns an error or None."""
        w, g = self.pair["w"], self.pair["gap"]
        P, N = self.pair["p"], self.pair["n"]
        m1 = ((T1["P"][0] + T1["N"][0]) / 2, (T1["P"][1] + T1["N"][1]) / 2)
        m2 = ((T2["P"][0] + T2["N"][0]) / 2, (T2["P"][1] + T2["N"][1]) / 2)
        bw = min(T1["w"], T2["w"])
        if math.hypot(m2[0] - m1[0], m2[1] - m1[1]) < 4.0:
            self.hdebug = []
            for first, second in ((P, N), (N, P)):
                key = {P: "P", N: "N"}
                mark = len(self.added)
                h1 = self.hop(first, T1[key[first]], T2[key[first]], bw, T1["dir"], T2["dir"])
                h2 = h1 and self.hop(second, T1[key[second]], T2[key[second]], bw, T1["dir"], T2["dir"])
                self.hdebug.append([first, h1, h2, [round(v, 2) for v in T1[key[first]]], [round(v, 2) for v in T2[key[first]]],
                                    T1["dir"], T2["dir"], bw])
                if h2:
                    return None
                for item in reversed(self.added[mark:]):
                    self.remove(item)
                del self.added[mark:]
            mark = len(self.added)
            err2 = self.layer_route(T1, T2, P, N)
            if err2 is None:
                return None
            while len(self.added) > mark:
                self.remove(self.added.pop())
            self.debug = {"hops": self.hdebug}
            return f"no short path between {T1['ref']} and {T2['ref']}; {err2}"
        R = g / 2 + w + self.c.clr + 0.02
        for bend in (1.0, 6.0):
            err = self._coupled(T1, T2, m1, m2, R, g, w, P, N, bend)
            if err is None or not err.startswith("pair corners too tight"):
                break
        if err is None:
            return None
        mark = len(self.added)
        err2 = self.layer_route(T1, T2, P, N)
        if err2 is None:
            return None
        while len(self.added) > mark:
            self.remove(self.added.pop())
        return f"{err}; {err2}"

    def _coupled(self, T1, T2, m1, m2, R, g, w, P, N, bend):
        bw = min(T1["w"], T2["w"])
        path = self.grid_route(m1, m2, T1["dir"], T2["dir"], R, (P, N), escape=1.2, bend=bend)
        if path is None or len(path) < 2:
            return f"no room for the pair between {T1['ref']} and {T2['ref']}"
        off = (g + w) / 2
        # a first/last step shorter than the pair is wide (left from pushing the ends off the
        # pads) collapses on the inner line: start/end the pair after it, the fan-out hops reach it
        path = _clean(path)
        stub = 2 * off + MIN_SEG
        while len(path) > 2 and math.hypot(path[1][0] - path[0][0], path[1][1] - path[0][1]) < stub:
            path.pop(0)
        while len(path) > 2 and math.hypot(path[-1][0] - path[-2][0], path[-1][1] - path[-2][1]) < stub:
            path.pop()
        path = _widen_chamfers(path, 2 * off * math.tan(math.pi / 8) + MIN_SEG + 0.02)
        dx, dy = _unit(path[1][0] - path[0][0], path[1][1] - path[0][1])
        # which side of the pair D+ is on: from the D- -> D+ vector across the pins
        v1 = (T1["P"][0] - T1["N"][0], T1["P"][1] - T1["N"][1])
        v2 = (T2["P"][0] - T2["N"][0], T2["P"][1] - T2["N"][1])
        ex, ey = _unit(path[-1][0] - path[-2][0], path[-1][1] - path[-2][1])

        def which(v, heading, fallback):
            # the pins' order across the direction the pair leaves in; a turn never swaps it, so
            # the terminal's exit direction decides (the first path step can run along the pins)
            c = v[0] * -heading[1] + v[1] * heading[0]
            if abs(c) < 1e-6 * max(1e-9, math.hypot(*v)):
                c = v[0] * -fallback[1] + v[1] * fallback[0]
            return 1.0 if c >= 0 else -1.0
        side = which(v1, T1["dir"], (dx, dy))
        side_end = which(v2, (-T2["dir"][0], -T2["dir"][1]), (ex, ey))
        swap = side != side_end          # the pins' order differs: one line crosses over on B.Cu
        off = (g + w) / 2
        key = {P: "P", N: "N"}
        dirs_in = (-dx, -dy)
        dirs_out = (ex, ey)
        r3 = lambda q: [round(q[0], 3), round(q[1], 3)]
        # normal: D+ on the side the first part has it. A swap is made at one end with a via
        # crossover, the lines on the other end's order there, and the coupled run stopped short
        # of the crossover end for room (a through-hole pin there needs a single via)
        attempts = [(None, side)] if not swap else [(-1, side), (0, side_end)]
        if swap and self.is_pth(T1) and not self.is_pth(T2):
            attempts.reverse()          # at a through-hole pin the crossover costs no extra via
        err = None
        for at, sd in attempts:
            pth = path if at is None else _cut(path, XOVER_ROOM, at)
            if pth is None:
                continue
            lines = {P: _clean(_offset(pth, sd * off)), N: _clean(_offset(pth, -sd * off))}
            if len(lines[P]) != len(lines[N]):
                pth = _clean(pth)
                lines = {P: _clean(_offset(pth, sd * off)), N: _clean(_offset(pth, -sd * off))}
                if len(lines[P]) != len(lines[N]):
                    self.debug = {"path": [r3(q) for q in pth], "P": [r3(q) for q in lines[P]],
                                  "N": [r3(q) for q in lines[N]], "T1": [r3(T1["P"]), r3(T1["N"]), T1["dir"]],
                                  "T2": [r3(T2["P"]), r3(T2["N"]), T2["dir"]], "bend": bend}
                    err = err or f"pair corners too tight between {T1['ref']} and {T2['ref']}"
                    continue
            if not all(self.c.path_clear(net, pts, [w] * (len(pts) - 1)) for net, pts in lines.items()):
                err = err or f"pair tracks too close to other copper between {T1['ref']} and {T2['ref']}"
                continue
            mark = len(self.added)
            for net, pts in lines.items():
                self.track(net, pts, w)
            self.debug = {"T1": [r3(T1["P"]), r3(T1["N"]), T1["dir"]], "T2": [r3(T2["P"]), r3(T2["N"]), T2["dir"]],
                          "path": [r3(q) for q in pth], "bw": bw}

            def hops(T, i, d_pin, d_line, nets_):
                for net in nets_:
                    a_, b_ = (T[key[net]], lines[net][0]) if i == 0 else (lines[net][-1], T[key[net]])
                    da, db = (d_pin, d_line) if i == 0 else (d_line, None)
                    if not self.hop(net, a_, b_, bw, da, db):
                        return False
                return True
            if at is None:
                if not hops(T1, 0, T1["dir"], dirs_in, (P, N)):
                    return f"no fan-out from {T1['ref']} to the pair"
                if not hops(T2, -1, None, dirs_out, (P, N)):
                    return f"no fan-in from the pair to {T2['ref']}"
                self.coupled.append(lines)
                return None
            T, Tn = (T2, T1) if at == -1 else (T1, T2)
            pin_pads = dict(zip((P, N), T["pads"]))
            along = (-ex, -ey) if at == -1 else (dx, dy)        # from the line end back along it
            done = False
            if hops(Tn, -1 - at, Tn["dir"] if at == -1 else None, dirs_in if at == -1 else dirs_out, (P, N)):
                inner = len(self.added)
                for X, Y in ((P, N), (N, P)):
                    ex_, ey_ = lines[X][at]
                    away = _unit(ex_ - lines[Y][at][0], ey_ - lines[Y][at][1])
                    if self.crossover(X, lines[X][at], pin_pads[X], T[key[X]], T["dir"], along, away, bw) and \
                            hops(T, at, T["dir"], dirs_in if at == 0 else dirs_out, (Y,)):
                        done = True
                        break
                    self.xdebug.append({"at": at, "x": X, "partner_hop": False})
                    while len(self.added) > inner:
                        self.remove(self.added.pop())
            else:
                self.xdebug.append({"at": at, "other_end_hops": False})
            if done:
                self.coupled.append(lines)
                self.crossovers += 1
                return None
            while len(self.added) > mark:          # undo this attempt (lines too), try the next
                self.remove(self.added.pop())
            err = f"D+/D- swap sides between {T1['ref']} and {T2['ref']} and no room for a via crossover"
        if swap:
            self.debug = {"crossover": self.xdebug}
        return err or f"no room for the pair between {T1['ref']} and {T2['ref']}"

    def match(self) -> float:
        """Bumps on the shorter track's coupled segments (longest first) until the skew is in
        tolerance; each bump goes on the side away from the partner track."""
        P, N = self.pair["p"], self.pair["n"]
        w, clr = self.pair["w"], self.c.clr
        skew = self.path_len(P) - self.path_len(N)
        if abs(skew) <= SKEW_TOL:
            return skew
        short = N if skew > 0 else P
        partner = P if short == N else N
        need = abs(skew)
        cands = []
        for lines in self.coupled:
            pts, other = lines[short], lines[partner]
            lay = lines.get("layer", "F.Cu")
            for k, (a, b) in enumerate(zip(pts, pts[1:])):
                ux, uy = _unit(b[0] - a[0], b[1] - a[1])
                ox = (other[k][0] + other[k + 1][0]) / 2 - (a[0] + b[0]) / 2
                oy = (other[k][1] + other[k + 1][1]) / 2 - (a[1] + b[1]) / 2
                side = -1.0 if (-uy * ox + ux * oy) > 0 else 1.0
                cands.append((math.hypot(b[0] - a[0], b[1] - a[1]), a, b, side, w, lay))
        coupled = {frozenset((tuple(a), tuple(b))) for _L, a, b, _s, _w, _l in cands}

        ends = {r for ref in getattr(self, "chain", []) for r in ref.split("+")}

        def under_part(a, b):     # under another part's body (its own end parts: pads are checked anyway)
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            return any(cb[0] <= mx <= cb[2] and cb[1] <= my <= cb[3]
                       for ref, cb in self.c.courtyards.items() if ref not in ends)
        for it in list(self.added):      # uncoupled pieces of the shorter track: either side
            if it[0] in ("t", "b") and it[2] == short and id(it[1]) not in self.stub_ids and \
                    frozenset((tuple(it[3]), tuple(it[4]))) not in coupled and not under_part(it[3], it[4]):
                L = math.hypot(it[4][0] - it[3][0], it[4][1] - it[3][1])
                lay = it[7].get("layer", "B.Cu") if it[0] == "b" else "F.Cu"
                cands += [(L - 0.01, tuple(it[3]), tuple(it[4]), 1.0, it[5], lay),
                          (L - 0.02, tuple(it[3]), tuple(it[4]), -1.0, it[5], lay)]
        self.match_log = []
        for L, a, b, side, tw, lay in sorted(cands, key=lambda t: -t[0]):
            self.match_log.append([round(L, 2), [round(v, 2) for v in a], [round(v, 2) for v in b], side, lay])
            if need <= SKEW_TOL / 3:
                break
            kind = "t" if lay == "F.Cu" else "b"
            item = next((it for it in self.added if it[0] == kind and it[2] == short and
                         {tuple(it[3]), tuple(it[4])} == {tuple(a), tuple(b)}), None)
            if item is None:
                continue
            # the smallest bumps that make up the whole skew here (they keep closest to the partner
            # and clear of other parts); if none can, the biggest that fit, then smaller ones
            caps = {amp: _bump_capacity(L, amp, tw, clr) for amp in AMPS}
            order = [a_ for a_ in AMPS if caps[a_] >= need] + [a_ for a_ in reversed(AMPS) if caps[a_] < need]
            for amp in order:
                take = min(need, caps[amp])
                if take < 0.05:
                    continue
                pts = _bumps(a, b, side, take, tw, clr, amps=(amp,))
                if pts is None:
                    continue
                if self._replace(item, short, pts, tw, lay):
                    need -= take
                    break
                item = self.added[-1]          # the original, put back
        return self.path_len(P) - self.path_len(N)

    def _replace(self, item, net, pts, tw, lay) -> bool:
        """Swap one segment of the pair for the polyline pts on its layer, if pts is clear;
        otherwise put the segment back (last in self.added)."""
        self.remove(item)
        self.added.remove(item)
        a, b = tuple(item[3]), tuple(item[4])
        if lay == "F.Cu":
            if self.c.path_clear(net, pts, [tw] * (len(pts) - 1)):
                for q, r in zip(pts, pts[1:]):
                    t = self.c.add_track(net, q[0], q[1], r[0], r[1], tw)
                    self.added.append(("t", t, net, q, r, tw))
                return True
            t = self.c.add_track(net, a[0], a[1], b[0], b[1], item[5])
            self.added.append(("t", t, net, a, b, item[5]))
            return False
        if self.bottom_clear(net, pts, tw, lay):
            for q, r in zip(pts, pts[1:]):
                self.bottom_track(net, q, r, tw, lay)
            return True
        self.bottom_track(net, a, b, item[5], lay)
        return False

    # ------------------------------------------------------------------ one pair
    def route(self, pair) -> dict:
        self.pair, self.added, self.stub_ids, self.coupled = pair, [], set(), []
        self.vdebug, self.hdebug = [], []
        self.debug = None
        self.crossovers = 0
        self.layer = None
        self.xdebug = []
        P, N = pair["p"], pair["n"]
        rep = {"p": P, "n": N, "ok": False}
        if P not in self.c.nets or N not in self.c.nets:
            rep["reason"] = "nets not on the board"
            return rep
        by = {}
        for net, k in ((P, "p"), (N, "n")):
            for pd, fp, pb in self.pads(net):
                by.setdefault(fp.GetReference(), {"p": [], "n": [], "fp": fp})[k].append((pd, fp, pb))
        parts = [r for r, v in by.items() if v["p"] and v["n"]]
        # two 2-pin parts side by side, one on each line (series AC-coupling capacitors, series
        # resistors): together they are one end of the pair
        lone_p = [r for r, v in by.items() if v["p"] and not v["n"] and v["fp"].GetPadCount() == 2]
        lone_n = [r for r, v in by.items() if v["n"] and not v["p"] and v["fp"].GetPadCount() == 2]

        def series(r):           # a series part: its other pin is on a net that carries the line on
            return {q.GetNetname() for q in by[r]["fp"].Pads()} - {P, N}

        def gap(r1, r2):
            a, b = self.pos(by[r1]["fp"]), self.pos(by[r2]["fp"])
            return math.hypot(a[0] - b[0], a[1] - b[1])
        # terminations to one rail or node (both far pins on the same net) are stubs, not the line
        lone_n = [r for r in lone_n if len(series(r)) == 1]
        for rp in [r for r in lone_p if len(series(r)) == 1]:
            far_p = next(iter(series(rp)))
            cand = sorted((r for r in lone_n if gap(rp, r) <= 3.0 and series(r) != series(rp)
                           and _mate_key(next(iter(series(r)))) == _mate_key(far_p)),
                          key=lambda r: gap(rp, r))
            if not cand:
                continue
            rn = cand[0]
            lone_n.remove(rn)
            a, b = self.pos(by[rp]["fp"]), self.pos(by[rn]["fp"])
            name = f"{rp}+{rn}"
            by[name] = {"p": by[rp]["p"], "n": by[rn]["n"], "fp": by[rp]["fp"],
                        "center": ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)}
            parts.append(name)
        conn = ([r for r in parts if r.startswith("J") and len(by[r]["p"]) == 2 and len(by[r]["n"]) == 2]
                or [r for r in parts if r.startswith("J")])
        if len(parts) < 2:
            rep["reason"] = "fewer than two parts on the pair"
            return rep
        chain = [conn[0] if conn else min(parts, key=lambda r: min(
            self.pos(by[r]["fp"])[0] - self.c.x0, self.c.x0 + self.c.w - self.pos(by[r]["fp"])[0],
            self.pos(by[r]["fp"])[1] - self.c.y0, self.c.y0 + self.c.h - self.pos(by[r]["fp"])[1]))]
        rest = [r for r in parts if r != chain[0]]
        if pair.get("kind") in TAPPED and rest:
            # field buses: the pair runs from the connector to the transceiver; ESD clamps and
            # termination sit beside it on short stubs (harmless at these bit rates)
            end = max(rest, key=lambda r: by[r]["fp"].GetPadCount())
            rep["taps"] = sorted(r for r in rest if r != end)
            rest = [end]
        while rest:
            here = self.pos(by[chain[-1]]["fp"])
            nxt = min(rest, key=lambda r: math.hypot(self.pos(by[r]["fp"])[0] - here[0], self.pos(by[r]["fp"])[1] - here[1]))
            chain.append(nxt)
            rest.remove(nxt)
        rep["chain"] = chain
        self.chain = chain
        w = pair["w"]

        def terminal(ref, pp, nn):
            fp = by[ref]["fp"]
            (ppd, _f1, ppb), (npd, _f2, npb) = pp, nn
            a, b = self.pos(ppd), self.pos(npd)
            mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            # the pair leaves across its two pins, on the side away from the body's centre (the
            # footprint origin is no guide: a terminal block's is pin 1); when the pins sit on a
            # line through the centre, towards the rest of the pair's parts
            cy_ = fp.GetCourtyard(pcbnew.F_CrtYd)
            bb = cy_.BBox() if cy_.OutlineCount() else fp.GetBoundingBox(False)
            fc = by[ref].get("center") or (mm(bb.GetCenter().x), mm(bb.GetCenter().y))
            nx, ny = -(a[1] - b[1]), a[0] - b[0]
            dd = nx * (mid[0] - fc[0]) + ny * (mid[1] - fc[1])
            if abs(dd) < 0.05 * math.hypot(nx, ny):
                others = [self.pos(by[r]["fp"]) for r in by if r != ref]
                if others:
                    ox, oy = sum(q[0] for q in others) / len(others), sum(q[1] for q in others) / len(others)
                    dd = nx * (ox - mid[0]) + ny * (oy - mid[1])
            d = _snap(nx, ny) if dd >= 0 else _snap(-nx, -ny)
            tw = max(self.c.rules["min_track"], min(w, self.short_side(ppb) * 0.8, self.short_side(npb) * 0.8))
            return {"P": a, "N": b, "dir": d, "w": tw, "ref": ref, "pads": (ppd, npd), "fp": fp}

        def fail(reason):
            self.rollback()
            rep["reason"] = reason
            rep["debug"] = getattr(self, "debug", None)
            return rep

        prev = None
        for k, ref in enumerate(chain):
            v = by[ref]
            if k == 0:
                if len(v["p"]) == 2 and len(v["n"]) == 2:
                    hint = None
                    if len(chain) > 1:
                        nxt = by[chain[1]]
                        here0 = self.pos(v["fp"])
                        near0 = lambda lst: self.pos(min(lst, key=lambda q: math.hypot(
                            self.pos(q[0])[0] - here0[0], self.pos(q[0])[1] - here0[1]))[0])
                        hint = {"p": near0(nxt["p"]), "n": near0(nxt["n"])}
                    prev = self.breakout(ref, v["p"], v["n"], w, hint)
                    if prev is None:
                        return fail(f"no breakout at {ref}")
                elif len(v["p"]) == 1 and len(v["n"]) == 1 and ref in getattr(self.c, "bga", {}):
                    prev = self.bga_escape(ref, v["p"][0], v["n"][0], w)
                    if prev is None:
                        return fail(f"{ref}: no escape for the pair out of the ball grid on top")
                elif len(v["p"]) == 1 and len(v["n"]) == 1:
                    prev = terminal(ref, v["p"][0], v["n"][0])
                else:
                    return fail(f"{ref}: unusual pin count on the pair")
                continue
            here = prev["P"][0] / 2 + prev["N"][0] / 2, prev["P"][1] / 2 + prev["N"][1] / 2
            if len(v["p"]) == 2 and len(v["n"]) == 2 and k < len(chain) - 1:     # flow-through
                near = lambda lst: sorted(lst, key=lambda q: math.hypot(self.pos(q[0])[0] - here[0], self.pos(q[0])[1] - here[1]))
                pin_p, pin_n = near(v["p"]), near(v["n"])
                t_in = terminal(ref, pin_p[0], pin_n[0])
                t_out = terminal(ref, pin_p[1], pin_n[1])
                if t_in["dir"] == t_out["dir"]:
                    return fail(f"{ref}: the pair does not pass through it")
                if not (self.escape_vias(v["fp"], t_in["pads"][0], t_in["pads"][1], t_in["dir"]) and
                        self.escape_vias(v["fp"], t_out["pads"][0], t_out["pads"][1], t_out["dir"])):
                    return fail(f"{ref}: no room for the vias of the pins between the lines")
                err = self.connect(prev, t_in)
                if err:
                    return fail(err)
                for net, a, b in ((P, t_in["P"], t_out["P"]), (N, t_in["N"], t_out["N"])):
                    if not self.hop(net, a, b, t_in["w"]):
                        return fail(f"{ref}: no straight path under the part")
                prev = t_out
            elif len(v["p"]) >= 1 and len(v["n"]) >= 1:
                near = lambda lst: min(lst, key=lambda q: math.hypot(self.pos(q[0])[0] - here[0], self.pos(q[0])[1] - here[1]))
                if ref in getattr(self.c, "bga", {}):
                    t_in = self.bga_escape(ref, near(v["p"]), near(v["n"]), w)
                    if t_in is None:
                        return fail(f"{ref}: no escape for the pair out of the ball grid on top")
                else:
                    t_in = terminal(ref, near(v["p"]), near(v["n"]))
                    if not self.escape_vias(v["fp"], t_in["pads"][0], t_in["pads"][1], t_in["dir"]):
                        return fail(f"{ref}: no room for the vias of the pins between the lines")
                err = self.connect(prev, t_in)
                if err:
                    return fail(err)
                prev = t_in
        skew_before = self.path_len(P) - self.path_len(N)
        skew = self.match()
        rep.update(ok=True, length_p_mm=round(self.path_len(P), 2), length_n_mm=round(self.path_len(N), 2),
                   skew_mm=round(skew, 3), skew_before_mm=round(skew_before, 3), width=w, gap=pair["gap"],
                   coupled_mm=round(sum(_length(l[P]) for l in self.coupled), 2))
        if self.crossovers:
            rep["crossovers"] = self.crossovers
        if self.layer:
            rep["layer"] = self.layer
            rep["return_vias"] = [[round(it[3][0] - self.c.x0, 2), round(it[3][1] - self.c.y0, 2)]
                                  for it in self.added if it[0] == "v" and it[2] not in (P, N)]
            rep["vias"] = sum(1 for it in self.added if it[0] == "v")
        if abs(skew) > SKEW_TOL:
            rep["match_log"] = getattr(self, "match_log", [])[:12]
        return rep


def route_pairs(ctx, pairs) -> list[dict]:
    r = PairRouter(ctx)
    return [r.route(p) for p in pairs]
