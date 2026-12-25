"""Assembly data and the final silkscreen check, read from the finished board (inside KiCad).

assembly(): per footprint its side, anchor, body centre (courtyard), pin 1, rotation, SMD/THT and
exclusions: what the pick-and-place file and the assembly map are made from.
silk_check(): visible silkscreen text that sits on a via, a pad or off the board after the tidy.
"""
import pcbnew

VIA_GAP = 0.1        # mm kept between silkscreen text and a via (prints badly over the bump)
PAD_GAP = 0.15       # mm to pads (the fab clips silk off exposed copper: text loses strokes)
EDGE_GAP = 0.3       # mm inside the board edge


def mm(v) -> float:
    return pcbnew.ToMM(v)


def _bbox(item) -> tuple:
    b = item.GetBoundingBox()
    return (mm(b.GetLeft()), mm(b.GetTop()), mm(b.GetRight()), mm(b.GetBottom()))


def _ink(txt) -> tuple:
    """Box of the text's strokes (KiCad's own bounding box adds line spacing around them)."""
    try:
        b = txt.GetEffectiveTextShape().BBox()
        return (mm(b.GetLeft()), mm(b.GetTop()), mm(b.GetRight()), mm(b.GetBottom()))
    except Exception:
        return _bbox(txt)


def _overlap(a, b, gap=0.0) -> bool:
    return a[0] < b[2] + gap and b[0] < a[2] + gap and a[1] < b[3] + gap and b[1] < a[3] + gap


def _pin1(fp):
    pads = [p for p in fp.Pads() if p.GetNumber()]
    for want in ("1", "A1", "A"):
        for p in pads:
            if p.GetNumber() == want:
                return p
    return None


def assembly(board) -> list:
    out = []
    attr = pcbnew
    for fp in board.GetFootprints():
        a = fp.GetAttributes()
        smd = bool(a & attr.FP_SMD)
        tht = bool(a & attr.FP_THROUGH_HOLE)
        cy = fp.GetCourtyard(pcbnew.B_CrtYd if fp.IsFlipped() else pcbnew.F_CrtYd)
        cb = cy.BBox() if cy.OutlineCount() else fp.GetBoundingBox(False)
        body = (mm(cb.GetCenter().x), mm(cb.GetCenter().y))
        pads = [p for p in fp.Pads()]
        if pads:
            px = [mm(p.GetPosition().x) for p in pads]
            py = [mm(p.GetPosition().y) for p in pads]
            pad_c = ((min(px) + max(px)) / 2, (min(py) + max(py)) / 2)
        else:
            pad_c = body
        p1 = _pin1(fp)
        out.append({
            "ref": fp.GetReference(), "value": fp.GetValue(),
            "footprint": str(fp.GetFPID().GetLibItemName()),
            "side": "bottom" if fp.IsFlipped() else "top",
            "x": round(mm(fp.GetPosition().x), 4), "y": round(mm(fp.GetPosition().y), 4),
            "rot": round(fp.GetOrientationDegrees() % 360, 2),
            "body": [round(body[0], 4), round(body[1], 4)],
            "pad_centre": [round(pad_c[0], 4), round(pad_c[1], 4)],
            "courtyard": [round(mm(cb.GetLeft()), 3), round(mm(cb.GetTop()), 3),
                          round(mm(cb.GetRight()), 3), round(mm(cb.GetBottom()), 3)],
            "pin1": [round(mm(p1.GetPosition().x), 3), round(mm(p1.GetPosition().y), 3)] if p1 else None,
            "pin1_name": p1.GetNumber() if p1 else None,
            "smd": smd, "tht": tht, "pads": len(pads),
            "has_model": len(fp.Models()) > 0,     # pad-only footprints (Tag-Connect, test points) have none
            "no_pos": bool(a & attr.FP_EXCLUDE_FROM_POS_FILES),
            "no_bom": bool(a & attr.FP_EXCLUDE_FROM_BOM),
            "dnp": bool(fp.IsDNP()) if hasattr(fp, "IsDNP") else False,
        })
    return out


def silk_check(board) -> list:
    """[{ref, issue}] for visible silkscreen text over a via or pad, or off the board."""
    vias = []
    for t in board.GetTracks():
        if isinstance(t, pcbnew.PCB_VIA):
            x, y, r = mm(t.GetPosition().x), mm(t.GetPosition().y), mm(t.GetWidth(pcbnew.F_Cu)) / 2
            vias.append((x - r, y - r, x + r, y + r))
    pads = [(_bbox(p), f"{fp.GetReference()}-{p.GetNumber()}") for fp in board.GetFootprints() for p in fp.Pads()]
    e = board.GetBoardEdgesBoundingBox()
    edge = (mm(e.GetLeft()) + EDGE_GAP, mm(e.GetTop()) + EDGE_GAP, mm(e.GetRight()) - EDGE_GAP,
            mm(e.GetBottom()) - EDGE_GAP)
    out = []
    for fp in board.GetFootprints():
        for txt in (fp.Reference(), fp.Value()):
            if not txt.IsVisible() or txt.GetLayer() not in (pcbnew.F_SilkS, pcbnew.B_SilkS):
                continue
            b = _ink(txt)
            if b[0] < edge[0] or b[1] < edge[1] or b[2] > edge[2] or b[3] > edge[3]:
                out.append({"ref": fp.GetReference(), "issue": "off the board edge"})
                continue
            via = next((v for v in vias if _overlap(b, v, VIA_GAP)), None)
            if via:
                out.append({"ref": fp.GetReference(), "issue": f"over a via at ({(via[0] + via[2]) / 2 - 100:.2f}, "
                                                             f"{(via[1] + via[3]) / 2 - 100:.2f})"})
                continue
            pad = next((n for pb, n in pads if _overlap(b, pb, PAD_GAP)), None)
            if pad:
                out.append({"ref": fp.GetReference(), "issue": f"within {PAD_GAP} mm of pad {pad}"})
    return out
