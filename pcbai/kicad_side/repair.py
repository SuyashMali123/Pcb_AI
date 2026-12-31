"""Finish what the autorouter left open (KiCad's Python, imported by board.py).

For every signal net (not the plane nets, which the pours connect) the copper is split into
islands of touching pads, tracks and vias. While a net has more than one island, the two closest
are joined by an A* search on a 0.1 mm grid over the signal layers, with vias between them, that
keeps the fab clearance to every other net's copper, the keepouts and the board edge. Routes are
octilinear (0/45/90 degrees) with a cost on bends and vias, the way a person would draw them.
"""
from __future__ import annotations

import heapq
import math

import pcbnew

MM = pcbnew.FromMM
GRID = 0.1
HOLE_CLEARANCE = 0.25    # mm copper to a drilled hole (KiCad board setup minimum)
MARGIN = 6.0          # mm around the two ends that the search may use
GAP_TRIES = 4         # island pairs tried, nearest first, before ripping up other nets
VIA_COST = 2.5        # mm of track a via is worth
BEND_COST = 0.3
DIRS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]


def mm(v: int) -> float:
    return pcbnew.ToMM(v)


def _seg_point_dist(ax, ay, bx, by, px, py) -> float:
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(ax + t * dx - px, ay + t * dy - py)


def _box_point_dist(b, px, py) -> float:
    return math.hypot(max(b[0] - px, 0.0, px - b[2]), max(b[1] - py, 0.0, py - b[3]))


def bga_boxes(board) -> list[tuple]:
    """Courtyard boxes of the BGAs: inside one, the "BGA fan-out" rule's smaller clearance holds
    between items that both touch it (as the board's rules file says)."""
    out = []
    for fp in board.GetFootprints():
        if "BGA" not in str(fp.GetFPID().GetLibItemName()).upper():
            continue
        cy = fp.GetCourtyard(pcbnew.F_CrtYd)
        if cy.OutlineCount():
            bb = cy.BBox()
            out.append((mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom())))
    return out


def _meets(a, b) -> bool:
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def islands(board, net: str) -> list[list[tuple]]:
    """Copper islands of one net: lists of (kind, layers, geometry, anchor point)."""
    items = []
    for fp in board.GetFootprints():
        for p in fp.Pads():
            if p.GetNetname() == net:
                lay = {pcbnew.F_Cu, pcbnew.B_Cu} if p.GetAttribute() == pcbnew.PAD_ATTRIB_PTH else {p.GetLayer()}
                if p.GetAttribute() == pcbnew.PAD_ATTRIB_PTH:
                    lay = {l for l in board.GetEnabledLayers().CuStack()}
                items.append(("pad", lay, p, (mm(p.GetPosition().x), mm(p.GetPosition().y))))
    for t in board.GetTracks():
        if t.GetNetname() != net:
            continue
        if isinstance(t, pcbnew.PCB_VIA):
            items.append(("via", set(board.GetEnabledLayers().CuStack()), t,
                          (mm(t.GetPosition().x), mm(t.GetPosition().y))))
        else:
            items.append(("track", {t.GetLayer()}, t, (mm(t.GetStart().x), mm(t.GetStart().y)),
                          (mm(t.GetEnd().x), mm(t.GetEnd().y))))
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def touch(a, b) -> bool:
        if not (a[1] & b[1]):
            return False
        pts_a = [a[3]] + ([a[4]] if a[0] == "track" else [])
        pts_b = [b[3]] + ([b[4]] if b[0] == "track" else [])
        for x, y in pts_a:
            if b[2].HitTest(pcbnew.VECTOR2I(MM(x), MM(y)), MM(0.005)):
                return True
        for x, y in pts_b:
            if a[2].HitTest(pcbnew.VECTOR2I(MM(x), MM(y)), MM(0.005)):
                return True
        return False
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if find(i) != find(j) and touch(items[i], items[j]):
                parent[find(i)] = find(j)
    groups: dict[int, list] = {}
    for i, it in enumerate(items):
        groups.setdefault(find(i), []).append(it)
    return list(groups.values())


def _points(island) -> list[tuple[float, float, set]]:
    out = []
    for it in island:
        out.append((it[3][0], it[3][1], it[1]))
        if it[0] == "track":
            out.append((it[4][0], it[4][1], it[1]))
    return out


class Grid:
    def __init__(self, board, plan, net, x0, y0, x1, y1, tw, layers, slack: float = GRID / 2):
        rules = plan["rules"]
        self.board, self.net, self.layers = board, net, layers
        # cells are tested at their centres: a diagonal step between two free cells can pass up to
        # half a cell closer to an obstacle's corner, so the margin covers that
        self.clr = rules["clearance"] + 0.02 + slack
        self.tw = tw
        self.vd, self.vdr = rules["via_diameter"], rules["via_drill"]
        bx0, by0 = 100.0, 100.0
        bw, bh = float(plan["board"]["width"]), float(plan["board"]["height"])
        edge = float(plan["board"].get("edge_clearance", 0.5))
        self.x0, self.y0 = max(bx0, x0), max(by0, y0)
        x1, y1 = min(bx0 + bw, x1), min(by0 + bh, y1)
        self.nx, self.ny = int((x1 - self.x0) / GRID) + 1, int((y1 - self.y0) / GRID) + 1
        n = self.nx * self.ny
        self.blocked = {L: bytearray(n) for L in layers}
        self.via_blocked = bytearray(n)
        R = self.clr + tw / 2
        Rv = self.clr + self.vd / 2
        # under a BGA (both items touching its courtyard) the rules file's local clearance holds
        bclr = rules.get("bga_clearance")
        self.bga = bga_boxes(board) if bclr is not None and bclr < rules["clearance"] else []
        dR = (rules["clearance"] - bclr) if self.bga else 0.0

        def inner(b, d):          # (the BGA box an obstacle touches, the distance kept inside it)
            k = next((k for k in self.bga if _meets(k, b)), None)
            return (k, d - dR) if k else None
        for fp in board.GetFootprints():
            for p in fp.Pads():
                if p.GetNetname() == net:
                    continue
                bb = p.GetBoundingBox()
                b = (mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom()))
                pth = p.GetAttribute() in (pcbnew.PAD_ATTRIB_PTH, pcbnew.PAD_ATTRIB_NPTH)
                # a drilled hole keeps the (larger) hole clearance on every layer
                hc = max(HOLE_CLEARANCE, float(plan["rules"].get("pth_hole_clearance") or 0.0))
                Rh = max(R, hc + 0.02 + slack + tw / 2) if pth else R
                for L in layers:
                    if pth or p.IsOnLayer(L):
                        self._box(self.blocked[L], b, Rh, inner=None if pth else inner(b, R))
                self._box(self.via_blocked, b, Rv + (0.1 if pth else 0.0))
        for t in board.GetTracks():
            if t.GetNetname() == net:
                continue
            if isinstance(t, pcbnew.PCB_VIA):
                x, y, r = mm(t.GetPosition().x), mm(t.GetPosition().y), mm(t.GetWidth(pcbnew.F_Cu)) / 2
                b = (x - r, y - r, x + r, y + r)
                for L in layers:
                    self._box(self.blocked[L], (x, y, x, y), r + R, inner=inner(b, r + R))
                self._box(self.via_blocked, (x, y, x, y), r + Rv)
            else:
                a = (mm(t.GetStart().x), mm(t.GetStart().y), mm(t.GetEnd().x), mm(t.GetEnd().y))
                hw = mm(t.GetWidth()) / 2
                b = (min(a[0], a[2]) - hw, min(a[1], a[3]) - hw, max(a[0], a[2]) + hw, max(a[1], a[3]) + hw)
                if t.GetLayer() in self.blocked:
                    self._seg(self.blocked[t.GetLayer()], a, hw + R, inner=inner(b, hw + R))
                self._seg(self.via_blocked, a, hw + Rv)
        zones = list(board.Zones()) + [z for fp in board.GetFootprints() for z in fp.Zones()]
        for z in zones:
            if not z.GetIsRuleArea():
                continue
            bb = z.Outline().BBox()
            b = (mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom()))
            if z.GetDoNotAllowTracks():
                for L in layers:
                    if z.IsOnLayer(L):
                        self._box(self.blocked[L], b, R, z)
            if z.GetDoNotAllowVias():
                self._box(self.via_blocked, b, Rv, z)
        for j in range(self.ny):
            for i in range(self.nx):
                x, y = self.x0 + i * GRID, self.y0 + j * GRID
                if (x < bx0 + edge + tw / 2 or x > bx0 + bw - edge - tw / 2
                        or y < by0 + edge + tw / 2 or y > by0 + bh - edge - tw / 2):
                    for L in layers:
                        self.blocked[L][j * self.nx + i] = 1
                if (x < bx0 + edge + self.vd / 2 or x > bx0 + bw - edge - self.vd / 2
                        or y < by0 + edge + self.vd / 2 or y > by0 + bh - edge - self.vd / 2):
                    self.via_blocked[j * self.nx + i] = 1

    def _range(self, lo, hi, d, origin, n):
        return max(0, int((lo - d - origin) / GRID)), min(n - 1, int((hi + d - origin) / GRID) + 1)

    @staticmethod
    def _limit(d, inner, x, y):
        """The distance kept at cell (x, y): the smaller BGA one inside the BGA's courtyard."""
        if inner is not None:
            k = inner[0]
            if k[0] <= x <= k[2] and k[1] <= y <= k[3]:
                return inner[1]
        return d

    def _box(self, arr, b, d, zone=None, inner=None):
        i0, i1 = self._range(b[0], b[2], d, self.x0, self.nx)
        j0, j1 = self._range(b[1], b[3], d, self.y0, self.ny)
        for j in range(j0, j1 + 1):
            y = self.y0 + j * GRID
            for i in range(i0, i1 + 1):
                x = self.x0 + i * GRID
                if zone is not None:
                    pt = pcbnew.VECTOR2I(MM(x), MM(y))
                    if zone.Outline().Contains(pt) or zone.Outline().SquaredDistance(pt) < MM(d) ** 2:
                        arr[j * self.nx + i] = 1
                elif _box_point_dist(b, x, y) < self._limit(d, inner, x, y):
                    arr[j * self.nx + i] = 1

    def _seg(self, arr, a, d, inner=None):
        i0, i1 = self._range(min(a[0], a[2]), max(a[0], a[2]), d, self.x0, self.nx)
        j0, j1 = self._range(min(a[1], a[3]), max(a[1], a[3]), d, self.y0, self.ny)
        for j in range(j0, j1 + 1):
            y = self.y0 + j * GRID
            for i in range(i0, i1 + 1):
                x = self.x0 + i * GRID
                if _seg_point_dist(a[0], a[1], a[2], a[3], x, y) < self._limit(d, inner, x, y):
                    arr[j * self.nx + i] = 1

    def cell(self, x, y):
        return int(round((x - self.x0) / GRID)), int(round((y - self.y0) / GRID))

    def xy(self, i, j):
        return self.x0 + i * GRID, self.y0 + j * GRID

    def free(self, L, i, j):
        return 0 <= i < self.nx and 0 <= j < self.ny and not self.blocked[L][j * self.nx + i]

    def search(self, starts, goals):
        """starts/goals: {(i, j, L)}; returns [(i, j, L), ...] or None."""
        layers = self.layers
        goal_set = set(goals)
        gx = [g[0] for g in goals]
        gy = [g[1] for g in goals]

        def h(i, j):
            return min(math.hypot(i - a, j - b) for a, b in zip(gx, gy)) * GRID
        openq = []
        best = {}
        for s in starts:
            best[(s, -1)] = 0.0
            heapq.heappush(openq, (h(s[0], s[1]), 0.0, s, -1, None))
        came = {}
        expanded = 0
        while openq:
            f, g, node, d, prev = heapq.heappop(openq)
            if (node, d) in came:
                continue
            came[(node, d)] = prev
            if node in goal_set:
                path = [(node, d)]
                while came[path[-1]] is not None:
                    path.append(came[path[-1]])
                return [p[0] for p in reversed(path)]
            expanded += 1
            if expanded > 400000:
                return None
            i, j, L = node
            for k, (di, dj) in enumerate(DIRS):
                ni, nj = i + di, j + dj
                if not self.free(L, ni, nj):
                    continue
                if di and dj and not (self.free(L, i + di, j) or self.free(L, i, j + dj)):
                    continue
                step = GRID * (1.4142 if di and dj else 1.0)
                cost = g + step + (BEND_COST if d >= 0 and d != k else 0.0)
                key = ((ni, nj, L), k)
                if cost < best.get(key, 1e9):
                    best[key] = cost
                    heapq.heappush(openq, (cost + h(ni, nj), cost, (ni, nj, L), k, (node, d)))
            if not self.via_blocked[j * self.nx + i]:
                for L2 in layers:
                    if L2 != L and self.free(L2, i, j):
                        key = ((i, j, L2), -1)
                        cost = g + VIA_COST
                        if cost < best.get(key, 1e9):
                            best[key] = cost
                            heapq.heappush(openq, (cost + h(i, j), cost, (i, j, L2), -1, (node, d)))
        return None


def _ends(grid, island, layers, other_pts):
    """Grid cells on an island's copper that a route may start from: free cells near its points."""
    out = set()
    for x, y, lay in _points(island):
        for L in layers:
            if L not in lay:
                continue
            i, j = grid.cell(x, y)
            for a in range(-3, 4):
                for b in range(-3, 4):
                    if grid.free(L, i + a, j + b):
                        cx, cy = grid.xy(i + a, j + b)
                        # the cell must sit on the island's own copper (so no stub is needed)
                        if any(it[2].HitTest(pcbnew.VECTOR2I(MM(cx), MM(cy)), 0) and L in it[1] for it in island):
                            out.add((i + a, j + b, L))
    return out


def _closest(isl):
    return _gaps(isl)[0]


def _gaps(isl):
    """Each pair of islands with its closest points, nearest pair first: when the nearest gap
    is boxed in, an island can still join its net somewhere else."""
    out = []
    for a in range(len(isl)):
        for b in range(a + 1, len(isl)):
            best = None
            for pa in _points(isl[a]):
                for pb in _points(isl[b]):
                    d = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
                    if best is None or d < best[0]:
                        best = (d, a, b, pa, pb)
            out.append(best)
    return sorted(out, key=lambda g: g[0])


def _rel(pt):
    return [round(pt[0] - 100, 2), round(pt[1] - 100, 2)]


def _connect(board, plan, net, nets, keep, layers, added) -> tuple[bool, list[dict], tuple | None]:
    """Join the islands of one net, closest first. Returns (all joined, report, the failed gap)."""
    classes = plan["rules"].get("classes", {})
    report = []
    for _round in range(6):
        isl = islands(board, net)
        if len(isl) < 2:
            return True, report, None
        tw = next((c["track"] for c in classes.values() if net in c.get("nets", [])), plan["rules"]["track"])
        tw = min(tw, 0.4)
        gaps = _gaps(isl)
        first_gap = (gaps[0][3], gaps[0][4])
        drawn = None
        for _d, a, b, pa, pb in gaps[:GAP_TRIES]:
            x0, x1 = min(pa[0], pb[0]) - MARGIN, max(pa[0], pb[0]) + MARGIN
            y0, y1 = min(pa[1], pb[1]) - MARGIN, max(pa[1], pb[1]) + MARGIN
            for slack in (GRID / 2, 0.0):      # safe margin first; a thin one only if checked exactly
                grid = Grid(board, plan, net, x0, y0, x1, y1, tw, layers, slack)
                starts = _ends(grid, isl[a], layers, None)
                goals = _ends(grid, isl[b], layers, None)
                path = grid.search(starts, goals) if starts and goals else None
                if path is None:
                    continue
                drawn = _draw(board, grid, path, nets[net], tw, keep)
                if slack or _clear(board, drawn, net, plan["rules"]["clearance"], plan["rules"].get("bga_clearance")):
                    break
                for it in drawn:
                    board.Remove(it)
                drawn = None
            if drawn is not None:
                break
        if drawn is None:
            return False, report, first_gap
        added += drawn
        report.append({"net": net, "ok": True, "from": _rel(pa), "to": _rel(pb), "cells": len(path)})
    isl = islands(board, net)
    if len(isl) < 2:
        return True, report, None
    g = _gaps(isl)[0]                   # still split after every round: say where, for the rip-up
    return False, report, (g[3], g[4])


def _seg_seg(ax, ay, bx, by, cx, cy, dx, dy) -> float:
    def orient(px, py, qx, qy, rx, ry):
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)
    if (orient(ax, ay, bx, by, cx, cy) * orient(ax, ay, bx, by, dx, dy) < 0 and
            orient(cx, cy, dx, dy, ax, ay) * orient(cx, cy, dx, dy, bx, by) < 0):
        return 0.0
    return min(_seg_point_dist(ax, ay, bx, by, cx, cy), _seg_point_dist(ax, ay, bx, by, dx, dy),
               _seg_point_dist(cx, cy, dx, dy, ax, ay), _seg_point_dist(cx, cy, dx, dy, bx, by))


def _box_seg(b, ax, ay, bx, by) -> float:
    if b[0] <= ax <= b[2] and b[1] <= ay <= b[3]:
        return 0.0
    edges = [(b[0], b[1], b[2], b[1]), (b[2], b[1], b[2], b[3]), (b[2], b[3], b[0], b[3]), (b[0], b[3], b[0], b[1])]
    return min(_seg_seg(ax, ay, bx, by, *e) for e in edges)


def _clear(board, made, net, clearance, bga_clearance=None) -> bool:
    """Exact check of new copper against every other net (pads by their bounding box, which is
    never smaller than the pad): the grid's coarse cells are not trusted when its margin is thin.
    Two items that both touch a BGA's courtyard keep the BGA clearance (the rules file's)."""
    pads = [p for fp in board.GetFootprints() for p in fp.Pads() if p.GetNetname() != net]
    others = [t for t in board.GetTracks() if t.GetNetname() != net]
    bgas = bga_boxes(board) if bga_clearance is not None and bga_clearance < clearance else []

    def clr(mine, theirs) -> float:
        return bga_clearance if any(_meets(k, mine) and _meets(k, theirs) for k in bgas) else clearance
    for it in made:
        if isinstance(it, pcbnew.PCB_VIA):
            x, y, r = mm(it.GetPosition().x), mm(it.GetPosition().y), mm(it.GetWidth(pcbnew.F_Cu)) / 2
            segs = [(x, y, x, y, r, None)]
        else:
            segs = [(mm(it.GetStart().x), mm(it.GetStart().y), mm(it.GetEnd().x), mm(it.GetEnd().y),
                     mm(it.GetWidth()) / 2, it.GetLayer())]
        for ax, ay, bx, by, hw, layer in segs:
            mine = (min(ax, bx) - hw, min(ay, by) - hw, max(ax, bx) + hw, max(ay, by) + hw)
            for p in pads:
                if layer is not None and not (p.IsOnLayer(layer) or p.GetAttribute() == pcbnew.PAD_ATTRIB_PTH):
                    continue
                bb = p.GetBoundingBox()
                box = (mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom()))
                c = clearance if p.GetAttribute() == pcbnew.PAD_ATTRIB_PTH else clr(mine, box)
                if _box_seg(box, ax, ay, bx, by) < hw + c - 0.001:
                    return False
            for t in others:
                if isinstance(t, pcbnew.PCB_VIA):
                    tx, ty, tr = mm(t.GetPosition().x), mm(t.GetPosition().y), mm(t.GetWidth(pcbnew.F_Cu)) / 2
                    c = clr(mine, (tx - tr, ty - tr, tx + tr, ty + tr))
                    if _seg_point_dist(ax, ay, bx, by, tx, ty) < hw + tr + c - 0.001:
                        return False
                    continue
                if layer is not None and t.GetLayer() != layer:
                    continue
                cx, cy, dx, dy = mm(t.GetStart().x), mm(t.GetStart().y), mm(t.GetEnd().x), mm(t.GetEnd().y)
                th = mm(t.GetWidth()) / 2
                c = clr(mine, (min(cx, dx) - th, min(cy, dy) - th, max(cx, dx) + th, max(cy, dy) + th))
                if _seg_seg(ax, ay, bx, by, cx, cy, dx, dy) < hw + th + c - 0.001:
                    return False
    return True


def _blockers(board, net, pa, pb, margin, protected):
    """Other nets' track segments in the box around a failed gap."""
    x0, x1 = min(pa[0], pb[0]) - margin, max(pa[0], pb[0]) + margin
    y0, y1 = min(pa[1], pb[1]) - margin, max(pa[1], pb[1]) + margin
    out = []
    for t in board.GetTracks():
        n = t.GetNetname()
        if n == net or n in protected or isinstance(t, pcbnew.PCB_VIA):
            continue
        ax, ay, bx, by = mm(t.GetStart().x), mm(t.GetStart().y), mm(t.GetEnd().x), mm(t.GetEnd().y)
        if max(ax, bx) >= x0 and min(ax, bx) <= x1 and max(ay, by) >= y0 and min(ay, by) <= y1:
            out.append(t)
    return out


def repair(board, plan: dict, nets: dict, keep: list) -> list[dict]:
    """Finish the connections the autorouter left open. If a connection is boxed in, rip up the
    other nets' segments in its way, route it, then route those nets again (rip-up and reroute);
    if any of them cannot be finished, everything is put back as it was."""
    skip = set(plan.get("planes", {}).values()) | {plan.get("gnd_net", "GND")}
    pair_nets = {n for dp in plan.get("diff_pairs", []) for n in (dp["p"], dp["n"])}
    # the outer layers and the inner signal layers (an inner layer it uses is not poured later)
    layers = [pcbnew.F_Cu] + [board.GetLayerID(n) for n in plan.get("inner_signal_layers", [])] + [pcbnew.B_Cu]
    report = []
    for net in sorted({t.GetNetname() for t in board.GetTracks()} | {p.GetNetname() for fp in board.GetFootprints()
                                                                    for p in fp.Pads()}):
        if not net or net in skip or net.startswith("unconnected-"):
            continue
        added: list = []
        ok, rep, gap = _connect(board, plan, net, nets, keep, layers, added)
        report += rep
        if ok:
            continue
        done = False
        for margin in (0.8, 1.6, 3.0):
            pa, pb = gap
            ripped = _blockers(board, net, pa, pb, margin, skip | pair_nets)
            if not ripped:
                continue
            victims = sorted({t.GetNetname() for t in ripped})
            for t in ripped:
                keep.append(t)
                board.Remove(t)
            new: list = []
            ok, rep2, _g = _connect(board, plan, net, nets, keep, layers, new)
            rerouted = []
            if ok:
                for v in victims:
                    vok, vrep, _g = _connect(board, plan, v, nets, keep, layers, new)
                    rerouted += vrep
                    ok = ok and vok
            if ok:
                report += rep2
                report.append({"net": net, "ok": True, "from": _rel(pa), "to": _rel(pb),
                               "ripped_up": victims, "rerouted": len(rerouted)})
                done = True
                break
            for t in new:                      # undo: the new copper out, the ripped segments back
                board.Remove(t)
            for t in ripped:
                board.Add(t)
        if not done:
            pa, pb = gap
            report.append({"net": net, "ok": False, "from": _rel(pa), "to": _rel(pb)})
    return report


def _draw(board, grid, path, netinfo, tw, keep):
    made = []
    # collapse runs of the same direction on the same layer into single segments; vias at layer changes
    pts = [path[0]]
    for k in range(1, len(path)):
        a, b = pts[-1], path[k]
        if b[2] != a[2]:
            pts.append(b)
            continue
        if len(pts) >= 2 and pts[-2][2] == a[2]:
            d1 = (a[0] - pts[-2][0], a[1] - pts[-2][1])
            d2 = (b[0] - a[0], b[1] - a[1])
            if d1[0] * d2[1] == d1[1] * d2[0] and d1[0] * d2[0] + d1[1] * d2[1] > 0:
                pts[-1] = b
                continue
        pts.append(b)
    for k in range(1, len(pts)):
        a, b = pts[k - 1], pts[k]
        ax, ay = grid.xy(a[0], a[1])
        bx, by = grid.xy(b[0], b[1])
        if a[2] != b[2]:
            v = pcbnew.PCB_VIA(board)
            v.SetPosition(pcbnew.VECTOR2I(MM(ax), MM(ay)))
            v.SetWidth(MM(grid.vd))
            v.SetDrill(MM(grid.vdr))
            v.SetNet(netinfo)
            board.Add(v)
            keep.append(v)
            made.append(v)
            continue
        if (ax, ay) == (bx, by):
            continue
        t = pcbnew.PCB_TRACK(board)
        t.SetStart(pcbnew.VECTOR2I(MM(ax), MM(ay)))
        t.SetEnd(pcbnew.VECTOR2I(MM(bx), MM(by)))
        t.SetWidth(MM(tw))
        t.SetLayer(a[2])
        t.SetNet(netinfo)
        board.Add(t)
        keep.append(t)
        made.append(t)
    return made


def plane_orphans(board, plan: dict, nets: dict, keep: list) -> list[dict]:
    """Pads of a plane net that the filled pour does not reach (a part over a plane void, such as
    a MagJack, or a pin cut off by a keepout): join each to copper of the same net that touches
    the pour, with a track on the outer layers. Call with the zones filled."""
    plane_nets = (set(plan.get("planes", {}).values()) | {plan.get("gnd_net", "GND")}) - {None}
    pair_nets = {n for dp in plan.get("diff_pairs", []) for n in (dp["p"], dp["n"])}
    layers = [pcbnew.F_Cu, pcbnew.B_Cu]
    report = []
    for net in sorted(plane_nets):
        zones = [z for z in board.Zones() if not z.GetIsRuleArea() and z.GetNetname() == net]
        if not zones or net not in nets:
            continue

        def on_pour(it) -> bool:
            pts = [it[3]] + ([it[4]] if it[0] == "track" else [])
            if it[0] == "pad":       # thermal relief: the pour starts a ring away from the pad
                r = max(mm(it[2].GetSize().x), mm(it[2].GetSize().y)) / 2 + \
                    max(mm(z.GetThermalReliefGap()) for z in zones) + 0.15
                pts += [(it[3][0] + r * math.cos(k * math.pi / 4), it[3][1] + r * math.sin(k * math.pi / 4))
                        for k in range(8)]
            for z in zones:
                for L in z.GetLayerSet().CuStack():
                    if L not in it[1]:
                        continue
                    if any(z.HitTestFilledArea(L, pcbnew.VECTOR2I(MM(x), MM(y)), 0) for x, y in pts):
                        return True
            return False
        for _round in range(12):
            isl = islands(board, net)
            fed = [g for g in isl if any(on_pour(it) for it in g)]
            orphans = [g for g in isl if not any(on_pour(it) for it in g)]
            if not fed or not orphans:
                break
            plane = [it for g in fed for it in g]
            _d, a, b, pa, pb = _closest([orphans[0], plane])
            tw = min(plan["rules"]["classes"].get("Power", {}).get("track", plan["rules"]["track"]), 0.4)
            x0, x1 = min(pa[0], pb[0]) - MARGIN, max(pa[0], pb[0]) + MARGIN
            y0, y1 = min(pa[1], pb[1]) - MARGIN, max(pa[1], pb[1]) + MARGIN
            path = None
            for w in (tw, plan["rules"]["track"]):
                grid = Grid(board, plan, net, x0, y0, x1, y1, w, layers)
                near = [it for it in plane if x0 <= it[3][0] <= x1 and y0 <= it[3][1] <= y1]
                starts = _ends(grid, orphans[0], layers, None)
                goals = _ends(grid, near, layers, None)
                path = grid.search(starts, goals) if starts and goals else None
                if path is not None:
                    _draw(board, grid, path, nets[net], w, keep)
                    report.append({"net": net, "ok": True, "plane_feed": True, "from": _rel(pa), "to": _rel(pb)})
                    break
            if path is None:
                rip = _feed_with_ripup(board, plan, net, nets, keep, layers, orphans[0], plane, pa, pb, tw,
                                       plane_nets | pair_nets)
                if rip is None:
                    report.append({"net": net, "ok": False, "plane_feed": True, "from": _rel(pa), "to": _rel(pb)})
                    break
                report.append({"net": net, "ok": True, "plane_feed": True, "from": _rel(pa), "to": _rel(pb),
                               "ripped_up": rip})
            board.BuildConnectivity()
    return report


def _feed_with_ripup(board, plan, net, nets, keep, layers, orphan, plane, pa, pb, tw, protected):
    """A boxed-in plane feed: the other nets' segments in its way come out, the feed is drawn,
    they are routed again; if any cannot be, everything goes back. Returns the nets ripped up,
    or None."""
    x0, x1 = min(pa[0], pb[0]) - MARGIN, max(pa[0], pb[0]) + MARGIN
    y0, y1 = min(pa[1], pb[1]) - MARGIN, max(pa[1], pb[1]) + MARGIN
    for margin in (0.8, 1.6, 3.0):
        ripped = _blockers(board, net, pa, pb, margin, protected)
        if not ripped:
            continue
        victims = sorted({t.GetNetname() for t in ripped})
        for t in ripped:
            keep.append(t)
            board.Remove(t)
        new: list = []
        grid = Grid(board, plan, net, x0, y0, x1, y1, tw, layers)
        near = [it for it in plane if x0 <= it[3][0] <= x1 and y0 <= it[3][1] <= y1]
        starts = _ends(grid, orphan, layers, None)
        goals = _ends(grid, near, layers, None)
        path = grid.search(starts, goals) if starts and goals else None
        ok = path is not None
        if ok:
            new += _draw(board, grid, path, nets[net], tw, keep)
            board.BuildConnectivity()
            for v in victims:
                vok, _rep, _g = _connect(board, plan, v, nets, keep, layers, new)
                ok = ok and vok
                if not ok:
                    break
        if ok:
            return victims
        for t in new:
            board.Remove(t)
        for t in ripped:
            board.Add(t)
        board.BuildConnectivity()
    return None
