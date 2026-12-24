"""EMI measures after routing (runs inside KiCad's Python, imported by board.py).

- outer GND pours on every board (top and bottom), so the outer layers are not bare;
- the pour is kept back from differential pairs (coplanar ground right beside them would pull
  their impedance down);
- GND stitching vias: a fence along the board edge and a grid across the board, wherever a via
  clears all other copper, so every GND layer is one low-impedance ground (and pour islands
  are tied in instead of removed);
- return-path check: every signal track should run over a solid plane on the next layer; the
  stretches without one (crossing a split, a gap between pours) are measured and reported.
"""
from __future__ import annotations

import math

import pcbnew

MM = pcbnew.FromMM
EDGE_PITCH = 4.0          # mm between stitching vias along the board edge (~lambda/20 at 3.5 GHz)
GRID_PITCH = 6.0          # mm between stitching vias across the board
MIN_GAP = 1.0             # mm; shorter unreferenced stretches are via antipads, not splits
SAMPLE = 0.2              # mm between return-path samples along a track


def mm(v: int) -> float:
    return pcbnew.ToMM(v)


def _seg_point_dist(ax, ay, bx, by, px, py) -> float:
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(ax + t * dx - px, ay + t * dy - py)


def _box_point_dist(b, px, py) -> float:
    return math.hypot(max(b[0] - px, 0.0, px - b[2]), max(b[1] - py, 0.0, py - b[3]))


def pair_keepback(board, plan: dict, clearance: float) -> int:
    """Rule areas (no copper pour) along every differential-pair track, on its own layer."""
    nets = {n for dp in plan.get("diff_pairs", []) for n in (dp["p"], dp["n"])}
    count = 0
    for t in list(board.GetTracks()):
        if isinstance(t, pcbnew.PCB_VIA) or t.GetNetname() not in nets:
            continue
        ax, ay, bx, by = mm(t.GetStart().x), mm(t.GetStart().y), mm(t.GetEnd().x), mm(t.GetEnd().y)
        L = math.hypot(bx - ax, by - ay)
        if L < 1e-6:
            continue
        ux, uy = (bx - ax) / L, (by - ay) / L
        nx, ny = -uy, ux
        r = mm(t.GetWidth()) / 2 + clearance
        corners = [(ax - ux * r + nx * r, ay - uy * r + ny * r), (bx + ux * r + nx * r, by + uy * r + ny * r),
                   (bx + ux * r - nx * r, by + uy * r - ny * r), (ax - ux * r - nx * r, ay - uy * r - ny * r)]
        z = pcbnew.ZONE(board)
        z.SetIsRuleArea(True)
        z.SetDoNotAllowZoneFills(True)
        z.SetDoNotAllowTracks(False)
        z.SetDoNotAllowVias(False)
        z.SetDoNotAllowPads(False)
        z.SetDoNotAllowFootprints(False)
        z.SetLayer(t.GetLayer())
        z.SetZoneName("diff pair: pour kept back")
        poly = z.Outline()
        poly.NewOutline()
        for x, y in corners:
            poly.Append(MM(x), MM(y))
        board.Add(z)
        count += 1
    return count


def void_areas(board, plan: dict) -> list[tuple[float, float, float, float]]:
    """Courtyards of the parts that must have no plane beneath (magnetics, MagJacks)."""
    out = []
    for ref in plan.get("no_plane_under", []):
        fp = board.FindFootprintByReference(ref)
        if fp is None:
            continue
        cy = fp.GetCourtyard(pcbnew.F_CrtYd)
        bb = cy.BBox() if cy.OutlineCount() else fp.GetBoundingBox(False)
        out.append((mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom())))
    return out


def plane_voids(board, plan: dict) -> int:
    """No copper pour on any layer under transformers / MagJacks (WIZnet, IEEE 802.3 practice):
    the isolation and the common-mode noise path stay clear of the ground and power planes."""
    count = 0
    n = int(plan["board"]["layers"])
    names = ["F.Cu"] + [f"In{i}.Cu" for i in range(1, n - 1)] + ["B.Cu"]
    for x0, y0, x1, y1 in void_areas(board, plan):
        for nm in names:
            z = pcbnew.ZONE(board)
            z.SetIsRuleArea(True)
            z.SetDoNotAllowZoneFills(True)
            z.SetDoNotAllowTracks(False)
            z.SetDoNotAllowVias(False)
            z.SetDoNotAllowPads(False)
            z.SetDoNotAllowFootprints(False)
            z.SetLayer(board.GetLayerID(nm))
            z.SetZoneName("no plane under the magnetics")
            poly = z.Outline()
            poly.NewOutline()
            for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
                poly.Append(MM(x), MM(y))
            board.Add(z)
            count += 1
    return count


def stitch(board, plan: dict, gnd) -> int:
    """GND vias along the edge and across the board where they clear everything else."""
    rules = plan["rules"]
    clr = rules["clearance"] + 0.02
    vd, vdr = rules["via_diameter"], rules["via_drill"]
    r = vd / 2
    x0, y0 = 100.0, 100.0
    w, h = float(plan["board"]["width"]), float(plan["board"]["height"])
    edge = float(plan["board"].get("edge_clearance", 0.5))
    gname = gnd.GetNetname()
    pads = []
    for fp in board.GetFootprints():
        for p in fp.Pads():
            bb = p.GetBoundingBox()
            pads.append((p.GetNetname(), (mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom()))))
    courts = []
    for fp in board.GetFootprints():
        cy = fp.GetCourtyard(pcbnew.F_CrtYd)
        if not cy.OutlineCount():
            cy = fp.GetCourtyard(pcbnew.B_CrtYd)
        if cy.OutlineCount():
            bb = cy.BBox()
            courts.append((mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom())))
    tracks, vias = [], []
    for t in board.GetTracks():
        if isinstance(t, pcbnew.PCB_VIA):
            vias.append((mm(t.GetPosition().x), mm(t.GetPosition().y), mm(t.GetWidth()) / 2))
        else:
            tracks.append((mm(t.GetStart().x), mm(t.GetStart().y), mm(t.GetEnd().x), mm(t.GetEnd().y),
                           mm(t.GetWidth()) / 2, t.GetNetname()))
    keep_v = [z for z in list(board.Zones()) + [z for fp in board.GetFootprints() for z in fp.Zones()]
              if z.GetIsRuleArea() and z.GetDoNotAllowVias()]
    pours = [z for z in board.Zones() if not z.GetIsRuleArea() and z.GetNetname() == gname]
    outer = [pcbnew.F_Cu, pcbnew.B_Cu]

    cands = []
    inset = edge + r + 0.3
    for k in range(int((w - 2 * inset) / EDGE_PITCH) + 1):
        x = x0 + inset + k * (w - 2 * inset) / max(1, int((w - 2 * inset) / EDGE_PITCH))
        cands += [(x, y0 + inset), (x, y0 + h - inset)]
    for k in range(1, int((h - 2 * inset) / EDGE_PITCH)):
        y = y0 + inset + k * (h - 2 * inset) / max(1, int((h - 2 * inset) / EDGE_PITCH))
        cands += [(x0 + inset, y), (x0 + w - inset, y)]
    gx = int((w - 2 * inset) / GRID_PITCH)
    gy = int((h - 2 * inset) / GRID_PITCH)
    for i in range(1, gx):
        for j in range(1, gy):
            cands.append((x0 + inset + i * (w - 2 * inset) / gx, y0 + inset + j * (h - 2 * inset) / gy))

    placed = 0
    for x, y in cands:
        if any(_box_point_dist(b, x, y) < r + (0.2 if n == gname and n else clr) for n, b in pads):
            continue
        if any(n != gname and _seg_point_dist(a, b, c, d, x, y) < r + hw + clr for a, b, c, d, hw, n in tracks):
            continue
        if any(math.hypot(x - vx, y - vy) < r + vr + max(clr, 0.3) for vx, vy, vr in vias):
            continue
        if any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in courts):
            continue
        pt = pcbnew.VECTOR2I(MM(x), MM(y))
        if any(z.Outline().Contains(pt) or z.Outline().SquaredDistance(pt) < MM(r + 0.05) ** 2 for z in keep_v):
            continue
        # it must tie a GND pour on an outer layer to the rest (otherwise it only adds a hole)
        if not any(z.IsOnLayer(L) and z.HitTestFilledArea(L, pt, 0) for z in pours for L in outer):
            continue
        v = pcbnew.PCB_VIA(board)
        v.SetPosition(pt)
        v.SetWidth(MM(vd))
        v.SetDrill(MM(vdr))
        v.SetNet(gnd)
        v.SetLocked(True)
        board.Add(v)
        vias.append((x, y, r))
        placed += 1
    return placed


def return_path(board, plan: dict) -> list[dict]:
    """Stretches of signal track without a plane (GND or power zone) on an adjacent layer."""
    n = int(plan["board"]["layers"])
    names = ["F.Cu"] + [f"In{i}.Cu" for i in range(1, n - 1)] + ["B.Cu"]
    ids = [board.GetLayerID(nm) for nm in names]
    plane_nets = set(plan.get("planes", {}).values()) | {plan.get("gnd_net", "GND")}
    zones = [z for z in board.Zones() if not z.GetIsRuleArea() and z.GetNetname() in plane_nets]
    ref_zones = {}
    for i, lid in enumerate(ids):
        adj = [ids[j] for j in (i - 1, i + 1) if 0 <= j < n]
        ref_zones[lid] = [(z, L) for L in adj for z in zones if z.IsOnLayer(L)]
    # the planes' small cut-outs around through-hole pins and vias (antipads): the return current
    # flows around them, so a track passing one still has its reference
    holes = []
    zc = float(plan["rules"].get("zone_clearance", 0.25))
    for fp in board.GetFootprints():
        for p in fp.Pads():
            if p.GetAttribute() in (pcbnew.PAD_ATTRIB_PTH, pcbnew.PAD_ATTRIB_NPTH):
                r = max(mm(p.GetSize().x), mm(p.GetSize().y)) / 2 + zc + 0.1
                holes.append((mm(p.GetPosition().x), mm(p.GetPosition().y), r))
    for v in board.GetTracks():
        if isinstance(v, pcbnew.PCB_VIA):
            holes.append((mm(v.GetPosition().x), mm(v.GetPosition().y), mm(v.GetWidth()) / 2 + zc + 0.1))
    voids = void_areas(board, plan)        # planes left out on purpose (magnetics): not a gap
    out: dict[str, dict] = {}
    for t in board.GetTracks():
        if isinstance(t, pcbnew.PCB_VIA) or t.GetNetname() in plane_nets or not t.GetNetname():
            continue
        refs = ref_zones.get(t.GetLayer(), [])
        ax, ay, bx, by = mm(t.GetStart().x), mm(t.GetStart().y), mm(t.GetEnd().x), mm(t.GetEnd().y)
        L = math.hypot(bx - ax, by - ay)
        k = max(1, int(L / SAMPLE))
        run, run_start = 0.0, None
        rec = out.setdefault(t.GetNetname(), {"net": t.GetNetname(), "length_mm": 0.0, "gap_mm": 0.0,
                                              "max_gap_mm": 0.0, "at": None})
        rec["length_mm"] += L

        def close_run():
            if run >= MIN_GAP:
                rec["gap_mm"] += run
                if run > rec["max_gap_mm"]:
                    rec["max_gap_mm"] = run
                    rec["at"] = [round(run_start[0] - 100, 2), round(run_start[1] - 100, 2)]
        for s in range(k + 1):
            x, y = ax + (bx - ax) * s / k, ay + (by - ay) * s / k
            pt = pcbnew.VECTOR2I(MM(x), MM(y))
            ok = any(z.HitTestFilledArea(Ly, pt, 0) for z, Ly in refs) or \
                any(math.hypot(x - hx, y - hy) < hr for hx, hy, hr in holes) or \
                any(v[0] - 0.5 <= x <= v[2] + 0.5 and v[1] - 0.5 <= y <= v[3] + 0.5 for v in voids)
            if ok:
                close_run()
                run, run_start = 0.0, None
            else:
                if run_start is None:
                    run_start = (x, y)
                run += L / k if s else 0.0
        close_run()
    res = []
    for rec in out.values():
        rec["length_mm"] = round(rec["length_mm"], 2)
        rec["gap_mm"] = round(rec["gap_mm"], 2)
        rec["max_gap_mm"] = round(rec["max_gap_mm"], 2)
        res.append(rec)
    return sorted(res, key=lambda r: -r["gap_mm"])
