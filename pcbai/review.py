"""Automatic design review: what was checked and passed, and what still needs a person.

Written next to the board as <name>_review.md after `pcbai pcb`. Everything in the "checked"
table comes from a real check (ERC, netlist comparison, DRC, the routing and thermal reports);
the "needs a human look" list is what the tool cannot judge, plus every warning it raised.
"""
from __future__ import annotations

import re
from pathlib import Path

PASS, WARN, FAIL = "pass", "check", "FAIL"
ESD_PART = re.compile(r"USBLC|TPD\d|ESD|PESD|TVS|SMF|SMBJ|SP05|PRTR", re.I)
EXTERNAL = re.compile(r"USB|connector|receptacle|jack|terminal|header", re.I)


def _supply_pins_without_cap(d) -> list[str]:
    """IC supply nets with no capacitor to GND in the same block."""
    c = d.circ
    rails = set(d.rails) - {"GND"}
    caps: dict[str, set[str]] = {}
    for net, conns in c.nets.items():
        for ref, _pin in conns:
            if ref.startswith("C") and ref in c.parts:
                others = {n for n, cs in c.nets.items() if any(r == ref for r, _ in cs)}
                if "GND" in others:
                    caps.setdefault(c.parts[ref].block, set()).update(others - {"GND"})
    missing = []
    for ref, part in sorted(c.parts.items()):
        if not ref.startswith("U") or ESD_PART.search(part.value):
            continue            # an ESD clamp's VBUS pin is a reference, not a supply to decouple
        nets = {n for n, cs in c.nets.items() if any(r == ref for r, _ in cs) and n in rails}
        for n in sorted(nets):
            if n not in caps.get(part.block, set()):
                missing.append(f"{ref} {part.value} on {n}")
    return missing


def checks(d, rep, erc_errors: int, erc_warnings: int, netlist_ok: bool) -> list[tuple[str, str, str]]:
    plan = getattr(rep, "plan", {}) or {}
    r, drc = rep.routing, rep.drc
    out = [("ERC (schematic electrical rules)", FAIL if erc_errors else WARN if erc_warnings else PASS,
            f"{erc_errors} errors, {erc_warnings} warnings"),
           ("Schematic matches the design netlist", PASS if netlist_ok else FAIL,
            "same nets and pins" if netlist_ok else "differs")]
    names = {"violations": "DRC clearances, widths, holes", "unconnected": "DRC: every connection routed",
             "parity": "Board matches the schematic", "footprint_internal": "Footprints' own pads"}
    for key, label in names.items():
        s = drc.get(key, {})
        res = FAIL if s.get("errors") else WARN if s.get("warnings") else PASS
        out.append((label, res, f"{s.get('errors', 0)} errors, {s.get('warnings', 0)} warnings "
                                + " ".join(s.get("types", []))))
    cls = plan.get("rules", {}).get("classes", {}).get("Power")
    if cls:
        out.append(("Power track width (IPC-2221, 10 C rise)", PASS,
                    f"{cls.get('track_target', cls.get('track'))} mm target, {r.get('widened_power', 0)} "
                    "segments widened after routing"))
    for dp in r.get("diff_pairs", []):
        if dp.get("ok"):
            z = next((p for p in plan.get("diff_pairs", []) if p["p"] == dp["p"]), {})
            imp = (f"{z.get('z')} ohm target {z.get('z_target')}" if z.get("controlled")
                   else "impedance not controlled (thick dielectric)")
            from pcbai.pcb import SKEW_MAX
            lim = SKEW_MAX.get(z.get("kind"), 1.25)
            out.append((f"Differential pair {dp['p'].strip('/')}/{dp['n'].strip('/')}",
                        PASS if abs(dp["skew_mm"]) <= lim and z.get("controlled", True) else WARN,
                        f"{dp['width']} / {dp['gap']} mm, {imp}, skew {dp['skew_mm']} mm "
                        f"(was {dp.get('skew_before_mm')}, limit {lim}), {dp['coupled_mm']} mm coupled"
                        + (f"; on stubs: {', '.join(dp['taps'])}" if dp.get("taps") else "")
                        + (f"; runs on {dp['layer']} ({dp.get('vias', 0)} vias incl. ground return)"
                           if dp.get("layer") else "")))
        elif dp.get("reason") and not dp["reason"].startswith("fewer than two parts"):
            out.append((f"Differential pair {dp.get('p')}/{dp.get('n')}", WARN, f"not coupled: {dp['reason']}"))
    if plan.get("no_plane_under"):
        out.append(("No planes under the magnetics (isolation, common-mode noise)", PASS,
                    f"{', '.join(plan['no_plane_under'])}: pours kept out on every layer; plane pins "
                    "fed by tracks"))
    for h in rep.thermal:
        res = {"ok": PASS, "warning": WARN, "error": FAIL}[h.verdict]
        out.append((f"Thermal {h.ref} {h.value}", res,
                    f"{h.loss_w:.2f} W, Tj ~{h.tj_c:.0f} C (theta_JA ~{h.theta_ja:.0f} C/W"
                    + (", current estimated" if h.current_estimated else "") + ")"))
    t = (getattr(rep, "sim", {}) or {}).get("thermal") or {}
    if t:
        res = {"ok": PASS, "warning": WARN, "error": FAIL}[t["verdict"]]
        top = sorted(t["parts"].items(), key=lambda kv: -kv[1]["board_c"])[:3]
        out.append(("Thermal map: heat spreading through the copper", res,
                    f"board max {t['max_c']} C at {t['hotspot']} mm ({t['total_w']} W, {t['ambient_c']:g} C "
                    "ambient, still air); under " + ", ".join(f"{k} {v['board_c']} C" for k, v in top)
                    + "; junction = board + P x theta_JB" + (f"; map: {Path(t['png']).name}" if t.get("png") else "")))
    for e in (getattr(rep, "sim", {}) or {}).get("emc", []):
        res = {"ok": PASS, "warning": WARN, "error": FAIL}[e["verdict"]]
        out.append((f"EMC estimate: {e['ic']} switching loop vs CISPR 32 class B (3 m)", res,
                    f"loop {e['loop_mm']} mm, {e['area_mm2']} mm^2 over its return plane, {e['fsw_mhz']} MHz, "
                    f"{e['i_a']} A: worst {e['field_dbuv']} dBuV/m at {e['f_mhz']} MHz, {e['margin_db']} dB margin "
                    "(differential mode only; cables usually dominate: do a pre-compliance scan)"))
    if r.get("thermal_pads"):
        added = r.get("thermal_vias", 0)
        out.append(("Exposed pads: solid connection + thermal vias", PASS,
                    f"{', '.join(r['thermal_pads'])}; "
                    + (f"{added} thermal vias added" if added else "thermal vias from the footprint")))
    if r.get("stitch_vias") is not None:
        out.append(("GND stitching and outer pours", PASS if r["stitch_vias"] else WARN,
                    f"{r['stitch_vias']} vias; pours on {'both outer layers' if r['stitch_vias'] else 'outer layers'}"
                    + (f", inner signal layers poured: {', '.join(r['gnd_poured'])}" if r.get("gnd_poured") else "")))
        bad = r.get("return_path_issues", [])
        out.append(("Return path: signals over an unbroken plane", WARN if bad else PASS,
                    "all signal tracks" if not bad else
                    "; ".join(f"{b['net'].split('/')[-1]} {b['gap_mm']} mm" for b in bad)))
    fixed = r.get("repaired", [])
    if fixed:
        ok = [f for f in fixed if f["ok"]]
        out.append(("Connections the autorouter left open", PASS if len(ok) == len(fixed) else WARN,
                    f"{len(ok)} of {len(fixed)} finished by the repair router ("
                    + ", ".join(sorted({f['net'].split('/')[-1] for f in fixed})) + ")"))
    lay = r.get("layout", [])
    if lay:
        bad = [i for i in lay if not i["ok"]]
        kinds = sorted({i["kind"].replace("_", " ") for i in lay})
        out.append(("Placement: " + ", ".join(kinds), WARN if bad else PASS,
                    f"{len(lay)} distances within limits" if not bad else
                    "; ".join(f"{i['ref']} {i['dist_mm']} mm from {i['target']} (max {i['limit_mm']})" for i in bad)))
    tps = [p for p in d.circ.parts.values() if p.ref.startswith("TP")]
    fids = [p for p in d.circ.parts.values() if p.ref.startswith("FID")]
    fine = any(re.search(r"QFN|QFP|DFN|BGA|_P0\.[3-6]\d*mm", p.footprint or "", re.I) for p in d.circ.parts.values())
    out.append(("Assembly and test: rail test points, fiducials",
                PASS if tps and (fids or not fine) else WARN,
                (f"test points on {', '.join(p.value for p in tps)}" if tps else "no test points")
                + (f"; {len(fids)} fiducials" if fids else "; no fiducials (fine-pitch parts present)" if fine else "")))
    silk = r.get("silk_issues")
    if silk is not None:
        hid = r.get("hidden_refs", [])
        out.append(("Silkscreen: references clear of pads, vias and the board edge", WARN if silk else PASS,
                    ("all visible references clear" if not silk else
                     "; ".join(f"{i['ref']} {i['issue']}" for i in silk))
                    + (f"; no room for {len(hid)} references ({', '.join(hid)}): on the Fab layer only"
                       if hid else "")))
    asm = getattr(rep, "assembly", None)
    if asm is not None:
        out.append(("Assembly files: BOM and placement list (JLCPCB format)",
                    FAIL if asm.mismatch else WARN if asm.off_centre else PASS,
                    f"{asm.placed} parts ({asm.smd} SMD, {asm.tht} through-hole"
                    + (f", bottom: {', '.join(asm.bottom)}" if asm.bottom else "") + ")"
                    + (f"; only in one list: {', '.join(asm.mismatch)}" if asm.mismatch else "")
                    + (f"; anchor off the body centre: {', '.join(f'{x} {v} mm' for x, v in asm.off_centre)}"
                       if asm.off_centre else "")
                    + (f"; {len(asm.no_stock)} without an LCSC number (choose them in the assembler's BOM tool "
                       "or add `lcsc:` to the parts)" if asm.no_stock else "; every part has an LCSC number")))
    for note in rep.routing.get("fab_notes", []):
        out.append(("Fab: vias in BGA pads", PASS if "JLCPCB" in note else WARN,
                    note + ("" if "JLCPCB" in note else "; confirm your board house offers it")))
    mech = getattr(rep, "mechanical", None)
    if mech is not None:
        top, bot = mech.tallest("top"), mech.tallest("bottom")
        lim = (d.spec.get("mechanical") or {})
        over = [x for x in mech.problems if "height limit" in x]
        out.append(("Mechanical: part heights from the 3D models", FAIL if over else WARN if mech.no_model else PASS,
                    (f"tallest on top {top[0]} {top[1]} mm" if top else "nothing on top")
                    + (f" (limit {lim['max_height_top_mm']} mm)" if lim.get("max_height_top_mm") is not None else "")
                    + (f", below {bot[0]} {bot[1]} mm" if bot else "")
                    + (f" (limit {lim['max_height_bottom_mm']} mm)" if bot and lim.get("max_height_bottom_mm")
                       is not None else "")
                    + (f"; no 3D model: {', '.join(sorted(mech.no_model))}" if mech.no_model else "")
                    + "".join(f"; {n}" for n in rep.routing.get("models_notes", []))))
        if mech.enclosure:
            e = mech.enclosure
            out.append(("Mechanical: fit in the enclosure", FAIL if e["hits"] else WARN if e["close"] else PASS,
                        f"{Path(e['file']).name}: "
                        + ("collides: " + ", ".join(f"{x} ({v} mm^3)" for x, v in e["hits"]) if e["hits"] else
                           "closer than " + str(e["clearance_mm"]) + " mm: " + ", ".join(f"{x} {v} mm" for x, v in e["close"])
                           if e["close"] else f"no collisions, nearest {e['nearest_mm']} mm")))
    missing = _supply_pins_without_cap(d)
    out.append(("Decoupling: a capacitor on every IC supply", WARN if missing else PASS,
                "every IC supply rail has one in its block" if not missing else "; ".join(missing)))
    ext = [p for p in d.circ.parts.values() if p.ref.startswith("J") and EXTERNAL.search(p.lib_id + p.value)]
    esd = [p for p in d.circ.parts.values() if ESD_PART.search(p.value)]
    if ext:
        usb = [p for p in ext if "USB" in (p.lib_id + p.value).upper()]
        out.append(("ESD protection at external connectors", PASS if esd or not usb else WARN,
                    (", ".join(p.value for p in esd) + " present") if esd
                    else "none found (USB needs ESD on D+/D-)" if usb else "no USB; check other connectors"))
    return out


def human_list(d, rep) -> list[str]:
    plan = getattr(rep, "plan", {}) or {}
    items = []
    for w in d.warnings:
        items.append(w)
    for w in rep.warnings:
        if w not in items:
            items.append(w)
    layers = int(plan.get("board", {}).get("layers", 2))
    std = [
        "Footprints against the exact ordering codes (package suffix, pin 1, pad sizes) and the "
        "3D view for collisions and connector overhang",
        "Placement against the mechanics: enclosure, mounting holes, connector positions, height limits",
        "Regulator layout against the datasheet's layout guidance (input capacitor loop, inductor and "
        "switch-node area, feedback trace away from the switch node)",
        "Real load currents: the thermal and track-width results use the spec's currents "
        "(or estimates where marked)",
        "BOM: availability, voltage ratings and dielectric of the capacitors, alternates",
        "Silkscreen: polarity, pin 1, connector labels, board name and revision",
        "Part orientation in the assembler's placement preview against <name>_assembly.png (red dot = pin 1): "
        "rotations are KiCad's, and the assembler turns some packages to its reel orientation "
        "(correct them with assembly.rotations in the spec)",
        "Test and programming access (debug header orientation, test points reachable by probes or a fixture)",
    ]
    if plan.get("diff_pairs"):
        std.insert(3, "Stackup with the fab: the pair geometry assumes "
                      f"{plan['diff_pairs'][0].get('dielectric_mm')} mm dielectric, er "
                      f"{plan['diff_pairs'][0].get('er')}; order impedance control if it matters")
    if layers >= 4:
        std.append("Plane splits: only the power plane carries more than one net; confirm no fast signal "
                   "on the layer next to a split")
    return items + std


def write_review(d, rep, path: Path, erc_errors: int = 0, erc_warnings: int = 0, netlist_ok: bool = True) -> Path:
    plan = getattr(rep, "plan", {}) or {}
    b = plan.get("board", {})
    rows = checks(d, rep, erc_errors, erc_warnings, netlist_ok)
    n_fail = sum(1 for _l, res, _d in rows if res == FAIL)
    n_warn = sum(1 for _l, res, _d in rows if res == WARN)
    verdict = (f"NOT READY: {n_fail} failed checks" if n_fail or rep.problems
               else f"Ready for human review ({n_warn} items to check)" if n_warn
               else "Ready for human review")
    lines = [f"# Design review: {d.spec.get('name', path.stem)}", "",
             f"**{verdict}.** Automatic checks pass where marked; the board still needs the human "
             "review below before it is ordered.", "",
             f"- Board: {b.get('layers')} layers, {b.get('width')} x {b.get('height')} mm, "
             f"stackup {' / '.join(b.get('stackup', [])) if isinstance(b.get('stackup'), list) else b.get('stackup', '')}",
             f"- Fab rules: {d.spec.get('fab', 'default')}: track {plan.get('rules', {}).get('track')} mm, clearance "
             f"{plan.get('rules', {}).get('clearance')} mm, via {plan.get('rules', {}).get('via_diameter')}/"
             f"{plan.get('rules', {}).get('via_drill')} mm",
             f"- Routing: {rep.routing.get('tracks', 0)} tracks, {rep.routing.get('vias', 0)} vias, "
             f"{rep.routing.get('length_mm', 0)} mm on {', '.join(rep.routing.get('routing_layers', []))}", "",
             "## Checked", "", "| Check | Result | Details |", "|---|---|---|"]
    for label, res, det in rows:
        lines.append(f"| {label} | {'**' + res + '**' if res != PASS else res} | {det.replace('|', '/')} |")
    if rep.problems:
        lines += ["", "## Problems", ""] + [f"- {p}" for p in rep.problems]
    pairs = [dp for dp in plan.get("diff_pairs", []) if dp.get("layers")]
    if pairs:
        b = plan.get("board", {})
        lines += ["", "## Impedance per layer", "",
                  "Width / gap for each pair on every signal layer (outer: IPC-2141 microstrip; inner: "
                  "stripline between its planes). These are KiCad design rules on the board: its router uses "
                  "them on whichever layer a pair goes, and DRC flags a wrong width. Dielectrics assumed: "
                  f"{d.spec.get('board', {}).get('dielectrics_mm', 'the standard build for ' + str(b.get('layers')) + ' layers')}"
                  " (set `board.dielectrics_mm` / `board.er` from the fab's stack-up).", "",
                  "| Pair | Target | " + " | ".join(pairs[0]["layers"]) + " |",
                  "|---|---|" + "---|" * len(pairs[0]["layers"])]
        for dp in pairs:
            cells = []
            for ln in pairs[0]["layers"]:
                g = dp["layers"].get(ln)
                cells.append(f"{g['w']} / {g['gap']} mm ({g['z']:g})" if g else "below min. track: keep on outer layers")
            lines.append(f"| {dp['p'].strip('/')}/{dp['n'].strip('/')} | {dp['z_target']:g} ohm | " + " | ".join(cells) + " |")
    lines += ["", "## Needs a human look", ""] + [f"- [ ] {i}" for i in human_list(d, rep)]
    notes = d.circ.block_notes
    if notes:
        lines += ["", "## Design notes (computed values)", ""]
        for blk, ns in notes.items():
            title = d.circ.blocks.get(blk, blk)
            lines.append(f"- **{title}**: " + "; ".join(ns))
    if rep.outputs:
        lines += ["", "## Outputs", ""] + [f"- {Path(o).name}" for o in rep.outputs]
    path.write_text("\n".join(lines) + "\n")
    return path
