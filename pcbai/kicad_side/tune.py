"""Length matching of single-ended net groups after routing (parallel buses: RMII, QSPI,
SDRAM/DDR data lanes, camera buses, or any group named in the spec).

Each group's nets are measured (routed track length). A net far longer than the group's
median (an autorouter detour) is routed again on the shortest free path first, in every group
before any is tuned (a net, such as an SDRAM clock, can be in two groups). Then every net
more than the group's tolerance shorter than the longest gets serpentine bumps (45-degree trapezoids) on its
longest straight segments until it is within tolerance. A bump only goes where it keeps the
board clearance plus a margin to every other net's copper on that layer, stays inside the
board edge clearance and out of keepouts, and keeps 3x its width between its own turns (so
the serpentine does not couple to itself). What cannot be matched is reported, never forced.

Runs inside KiCad's Python, after the autorouter and the repair router, before the pours.
"""

from __future__ import annotations

import math

import pcbnew

from diffpair import _bump_capacity, _bumps, _seg_point_dist, _seg_seg_dist, _box_seg_dist

AMPS = (0.4, 0.6, 0.8, 1.0, 1.5, 2.0)
MIN_SEG_MM = 1.5          # shorter straight segments are not worth a serpentine
MARGIN_MM = 0.05          # over the clearance rule, for rounding in DRC


def mm(v) -> float:
    return pcbnew.ToMM(v)


def bare(n: str) -> str:
    return n.rsplit("/", 1)[-1]


def net_lengths(board, nets: set[str]) -> dict[str, float]:
    out = {n: 0.0 for n in nets}
    for t in board.GetTracks():
        if not isinstance(t, pcbnew.PCB_VIA) and t.GetNetname() in out:
            out[t.GetNetname()] += mm(t.GetLength())
    return out


class Copper:
    """Other nets' copper per layer, for clearance checks of new bump segments."""

    def __init__(self, board, plan: dict):
        r = plan["rules"]
        self.clr = max(r.get("clearance", 0.15), max((c.get("clearance", 0) for c in r.get("classes", {}).values()),
                                                     default=0)) + MARGIN_MM
        b = plan["board"]
        e = max(b.get("edge_clearance", 0.5), r.get("edge_clearance", 0.3))
        x0, y0 = 100.0, 100.0
        self.frame = (x0 + e, y0 + e, x0 + b["width"] - e, y0 + b["height"] - e)
        pair_nets = {dp[k] for dp in plan.get("diff_pairs", []) for k in ("p", "n")}
        self.pair_gap = {n: max(0.5, 3 * dp["gap"]) for dp in plan.get("diff_pairs", [])
                         for n in (dp["p"], dp["n"])} if pair_nets else {}
        self.segs: dict[int, list] = {}
        self.vias: list = []
        self.pads: dict[int, list] = {}
        for t in board.GetTracks():
            if isinstance(t, pcbnew.PCB_VIA):
                self.vias.append((mm(t.GetPosition().x), mm(t.GetPosition().y), mm(t.GetWidth(pcbnew.F_Cu)) / 2,
                                  t.GetNetname()))
            else:
                self.add_seg(t.GetLayer(), mm(t.GetStart().x), mm(t.GetStart().y), mm(t.GetEnd().x),
                             mm(t.GetEnd().y), mm(t.GetWidth()) / 2, t.GetNetname(), t)
        for fp in board.GetFootprints():
            for p in fp.Pads():
                bb = p.GetBoundingBox()
                box = (mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom()))
                for layer in (pcbnew.F_Cu, pcbnew.B_Cu, *[board.GetLayerID(n) for n in plan.get("inner_signal_layers", [])]):
                    if p.IsOnLayer(layer):
                        self.pads.setdefault(layer, []).append((box, p.GetNetname()))
        self.keepouts = []
        for z in board.Zones():
            if z.GetIsRuleArea() and z.GetDoNotAllowTracks():
                bb = z.GetBoundingBox()
                self.keepouts.append(((mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom())),
                                      {board.GetLayerName(l) for l in z.GetLayerSet().Seq()}))
        self.board = board

    def add_seg(self, layer, ax, ay, bx, by, hw, net, item=None):
        self.segs.setdefault(layer, []).append([ax, ay, bx, by, hw, net, item])

    def clear(self, layer, net: str, pts, w: float, skip=None) -> bool:
        lname = self.board.GetLayerName(layer)
        fx0, fy0, fx1, fy1 = self.frame
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            for x, y in ((ax, ay), (bx, by)):
                if not (fx0 + w / 2 <= x <= fx1 - w / 2 and fy0 + w / 2 <= y <= fy1 - w / 2):
                    return False
            lo_x, hi_x, lo_y, hi_y = min(ax, bx) - 3, max(ax, bx) + 3, min(ay, by) - 3, max(ay, by) + 3
            for box, layers in self.keepouts:
                if lname in layers and _box_seg_dist(box, ax, ay, bx, by) < w / 2 + MARGIN_MM:
                    return False
            for s in self.segs.get(layer, []):
                cx, cy, dx, dy, hw, n_, item = s
                if n_ == net or item is skip or max(cx, dx) < lo_x or min(cx, dx) > hi_x or \
                        max(cy, dy) < lo_y or min(cy, dy) > hi_y:
                    continue
                need = max(self.clr, self.pair_gap.get(n_, 0.0))
                if _seg_seg_dist(ax, ay, bx, by, cx, cy, dx, dy) < hw + w / 2 + need:
                    return False
            for vx, vy, vr, n_ in self.vias:
                if n_ != net and lo_x <= vx <= hi_x and lo_y <= vy <= hi_y and \
                        _seg_point_dist(ax, ay, bx, by, vx, vy) < vr + w / 2 + self.clr:
                    return False
            for box, n_ in self.pads.get(layer, []):
                if n_ != net and box[2] >= lo_x and box[0] <= hi_x and box[3] >= lo_y and box[1] <= hi_y and \
                        _box_seg_dist(box, ax, ay, bx, by) < w / 2 + self.clr:
                    return False
        return True


def _serpentine(cu: Copper, t, need: float):
    """Replace straight track t with a bumped polyline adding up to `need` mm: (added, pts) or None."""
    a = (mm(t.GetStart().x), mm(t.GetStart().y))
    b = (mm(t.GetEnd().x), mm(t.GetEnd().y))
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    w = mm(t.GetWidth())
    spacing = max(3 * w, cu.clr) - w - 0.1          # _bumps spaces turns by w + spacing + 0.1
    net, layer = t.GetNetname(), t.GetLayer()
    best = None
    for amp in AMPS:
        cap = _bump_capacity(L, amp, w, spacing)
        if cap <= 0.05:
            continue
        take = min(need, cap)
        for side in (1.0, -1.0):
            pts = _bumps(a, b, side, take, w, spacing, amps=(amp,))
            if pts and cu.clear(layer, net, pts, w, skip=t):
                if best is None or take > best[0] + 1e-6:
                    best = (take, pts)
                break
        if best and best[0] >= need - 1e-6:
            break
    return best


def shorten_outliers(board, plan: dict, keep: list, nets: list[str], tol: float) -> list[dict]:
    """Nets of a group much longer than the rest (an autorouter detour; bumps cannot shorten a
    net): ripped up (the unlocked copper only: fan-out, dog-bones and pair routes stay) and routed
    again on the shortest free path by the repair router. Kept only if the net is whole and
    shorter, else put back as it was."""
    import repair
    lens = {n: L for n, L in net_lengths(board, set(nets)).items() if L > 0}
    if len(lens) < 3:
        return []
    med = sorted(lens.values())[len(lens) // 2]
    layers = [pcbnew.F_Cu] + [board.GetLayerID(n) for n in plan.get("inner_signal_layers", [])] + [pcbnew.B_Cu]
    out = []
    for net, L in sorted(lens.items(), key=lambda kv: -kv[1]):
        if L <= med + tol:
            break
        old = [t for t in board.GetTracks() if t.GetNetname() == net and not t.IsLocked()]
        if not old:
            continue
        netmap = {net: old[0].GetNet()}
        for t in old:
            keep.append(t)
            board.Remove(t)
        new: list = []
        try:
            ok, _rep, _gap = repair._connect(board, plan, net, netmap, keep, layers, new)
        except Exception:
            ok = False
        L2 = net_lengths(board, {net}).get(net, 0.0)
        if ok and 0 < L2 < L - 0.5:
            out.append({"net": bare(net), "before": round(L, 2), "after": round(L2, 2)})
            continue
        out.append({"net": bare(net), "before": round(L, 2), "kept": True,
                    "why": f"the repair router found {L2:.2f} mm" if ok else "the repair router found no free path"})
        for t in new:
            board.Remove(t)
        for t in old:
            board.Add(t)
    return out


def match_groups(board, plan: dict, keep: list) -> list[dict]:
    groups = plan.get("length_groups") or []
    if not groups:
        return []
    by_bare: dict[str, str] = {}
    for t in board.GetTracks():
        by_bare.setdefault(bare(t.GetNetname()), t.GetNetname())
    for fp in board.GetFootprints():
        for p in fp.Pads():
            if p.GetNetname():
                by_bare.setdefault(bare(p.GetNetname()), p.GetNetname())
    # 1. every group's detours first: a net can be in two groups (the SDRAM clock is in the data
    # and the address/command groups), so no group is tuned to lengths another pass will change
    report, work = [], []
    for g in groups:
        nets = [by_bare[bare(n)] for n in g["nets"] if bare(n) in by_bare]
        tol = float(g.get("tolerance_mm", 5.0))
        rep = {"name": g["name"], "tolerance_mm": tol, "nets": [bare(n) for n in nets],
               "missing": [n for n in g["nets"] if bare(n) not in by_bare]}
        rep["before"] = {bare(n): round(L, 2) for n, L in net_lengths(board, set(nets)).items()}
        tried = shorten_outliers(board, plan, keep, nets, tol)
        rep["shortened"] = [r for r in tried if not r.get("kept")]
        rep["not_shortened"] = [r for r in tried if r.get("kept")]
        report.append(rep)
        work.append((rep, nets, tol))
    # 2. serpentine on the short nets of each group
    cu = Copper(board, plan)
    for rep, nets, tol in work:
        routed = {n: L for n, L in net_lengths(board, set(nets)).items() if L > 0}
        rep["spread_before_mm"] = round(max(routed.values()) - min(routed.values()), 2) if routed else 0.0
        rep["bumps"] = 0
        if len(routed) < 2:
            continue
        target = max(routed.values())
        for net, L in sorted(routed.items(), key=lambda kv: kv[1]):
            need = target - L - 0.25 * tol            # land inside the window, not on its edge
            if target - L <= tol:
                continue
            segs = sorted((t for t in board.GetTracks() if not isinstance(t, pcbnew.PCB_VIA)
                           and t.GetNetname() == net and mm(t.GetLength()) >= MIN_SEG_MM
                           and not isinstance(t, pcbnew.PCB_ARC)),
                          key=lambda t: -t.GetLength())
            for t in segs:
                if need <= 0.05:
                    break
                got = _serpentine(cu, t, need)
                if got is None:
                    continue
                take, pts = got
                layer, w = t.GetLayer(), t.GetWidth()
                netinfo = t.GetNet()
                cu.segs[layer] = [s for s in cu.segs.get(layer, []) if s[6] is not t]   # the old segment is gone
                board.Remove(t)
                for q0, q1 in zip(pts, pts[1:]):
                    nt = pcbnew.PCB_TRACK(board)
                    nt.SetStart(pcbnew.VECTOR2I(pcbnew.FromMM(q0[0]), pcbnew.FromMM(q0[1])))
                    nt.SetEnd(pcbnew.VECTOR2I(pcbnew.FromMM(q1[0]), pcbnew.FromMM(q1[1])))
                    nt.SetWidth(w)
                    nt.SetLayer(layer)
                    nt.SetNet(netinfo)
                    board.Add(nt)
                    keep.append(nt)
                    cu.add_seg(layer, q0[0], q0[1], q1[0], q1[1], mm(w) / 2, net, nt)
                need -= take
                rep["bumps"] += 1
    # 3. the final lengths of every group (after all of the passes above)
    for rep, nets, tol in work:
        after = net_lengths(board, set(nets))
        lens = [L for L in after.values() if L > 0]
        spread = max(lens) - min(lens) if len(lens) > 1 else 0.0
        rep.update(after={bare(n): round(L, 2) for n, L in after.items()}, spread_mm=round(spread, 2),
                   ok=spread <= tol + 1e-6)
    return report
