import shutil
import tempfile
import unittest
from pathlib import Path

from pcbai.pcb import (FABS, STACKUPS, _move_net_to_default_class, copper_layers, footprint_internal,
                       set_routing_layers, strip_plane_nets, summarize_drc)

DSN = """(pcb x
  (network
    (net GND
      (pins C1-2 U1-7 U3-4)
    )
    (net +3V3
      (pins C1-1 U3-3)
    )
    (net /SDA
      (pins U1-46 U3-1)
    )
    (class kicad_default /SDA
      (circuit
      )
    )
    (class Power +3V3 GND VBUS
      (circuit
      )
    )
  )
)
"""


class TestDsn(unittest.TestCase):
    def test_strip_and_keep(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "b.dsn"
            f.write_text(DSN)
            strip_plane_nets(f, {"GND", "+3V3"}, {"GND": {"U3-4", "C1-2"}})
            text = f.read_text()
        self.assertIn("(net GND\n      (pins C1-2 U3-4)", text)
        self.assertNotIn("U1-7", text)
        self.assertIn("(net +3V3\n      \n", text)               # all +3V3 pads reach the plane by vias
        self.assertIn("(pins U1-46 U3-1)", text)                  # signal nets untouched
        # the kept short hop moves to the thin default class
        self.assertIn("(class kicad_default GND /SDA", text)
        self.assertIn("(class Power +3V3 VBUS", text)

    def test_move_class_quoted(self):
        t = '(class kicad_default /A\n  (circuit\n(class USB /USB_D+ "/USB_D-"\n  (circuit'
        out = _move_net_to_default_class(t, '"/USB_D-"')
        self.assertIn('(class USB /USB_D+\n', out)
        self.assertIn('(class kicad_default "/USB_D-" /A', out)


class TestStackups(unittest.TestCase):
    def test_every_signal_layer_has_a_plane_beside_it(self):
        for n, roles in STACKUPS.items():
            self.assertEqual(len(roles), n)
            self.assertEqual(len(copper_layers(n)), n)
            if n == 2:
                continue
            self.assertEqual(roles.count("PWR"), 1)
            for i, r in enumerate(roles):
                if r == "SIG":
                    near = roles[max(0, i - 1):i] + roles[i + 1:i + 2]
                    self.assertTrue({"GND", "PWR"} & set(near), (n, i))

    def test_routing_layers_in_dsn(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "b.dsn"
            f.write_text("(layer In2.Cu\n  (type signal)\n)\n(layer F.Cu\n  (type signal)\n)\n"
                         "(plane GND (polygon In1.Cu 0  0 0  1 1))\n", encoding="utf-8")
            set_routing_layers(f, ["In2.Cu"], drop_planes=True)
            t = f.read_text(encoding="utf-8")
        self.assertIn("(layer In2.Cu\n  (type power)", t)
        self.assertIn("(layer F.Cu\n  (type signal)", t)
        self.assertNotIn("(plane", t)


class TestDiffPair(unittest.TestCase):
    def test_impedance(self):
        from pcbai.pcb import diff_impedance, diff_pair_geometry
        w = diff_pair_geometry(90.0, 0.21, 4.4, 0.2, 0.09)       # JLCPCB 4-layer, 7628 prepreg
        self.assertAlmostEqual(w, 0.29, places=2)
        self.assertAlmostEqual(diff_impedance(w, 0.2, 0.21, 4.4), 90.0, delta=1.0)
        self.assertIsNone(diff_pair_geometry(90.0, 1.5, 4.5, 0.2, 0.09))   # 2 layers: out of reach

    def test_geometry(self):
        import math
        from pcbai.kicad_side.diffpair import GAIN, _bumps, _clean, _length, _offset
        left = _offset([(0, 0), (10, 0), (10, 10)], 0.25)          # normal (-dy, dx): +x heading -> +y
        self.assertEqual([tuple(round(v, 3) for v in q) for q in left], [(0, 0.25), (9.75, 0.25), (9.75, 10)])
        cleaned = _clean([(0, 0), (5, 0), (5.05, 0.05), (10, 0)])
        self.assertEqual((cleaned[0], cleaned[-1], len(cleaned)), ((0, 0), (10, 0), 3))
        self.assertTrue(all(math.hypot(b[0] - a[0], b[1] - a[1]) >= 0.1 for a, b in zip(cleaned, cleaned[1:])))
        pts = _bumps((0, 0), (10, 0), 1.0, 0.7, 0.29, 0.17)
        self.assertAlmostEqual(_length(pts) - 10, 0.7, places=6)
        for a, b in zip(pts, pts[1:]):
            dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
            self.assertTrue(dx < 1e-9 or dy < 1e-9 or abs(dx - dy) < 1e-9, (a, b))   # 0/45/90 degrees only
        self.assertGreater(GAIN, 0.8)
        self.assertLess(max(q[1] for q in pts), 1.01)


class TestDrc(unittest.TestCase):
    def v(self, typ, a, b, sev="error"):
        return {"type": typ, "severity": sev, "items": [{"description": a}, {"description": b}]}

    def test_footprint_internal(self):
        self.assertTrue(footprint_internal(self.v("hole_clearance", "Pad B12 [GND] of J1 on F.Cu", "NPTH pad of J1")))
        self.assertFalse(footprint_internal(self.v("hole_clearance", "Pad 1 of J1 on F.Cu", "Pad 2 of R3 on F.Cu")))
        self.assertFalse(footprint_internal(self.v("clearance", "Track [GND] on F.Cu", "Pad 1 of J1 on F.Cu")))

    def test_summary(self):
        data = {"violations": [self.v("hole_clearance", "Pad B1 [GND] of J1 on F.Cu", "NPTH pad of J1"),
                               self.v("clearance", "Track [A] on F.Cu", "Via [B] on F.Cu - B.Cu")],
                "unconnected_items": [], "schematic_parity": []}
        s = summarize_drc(data)
        self.assertEqual(s["violations"]["errors"], 1)
        self.assertEqual(s["footprint_internal"], {"errors": 0, "warnings": 1, "types": ["warning:hole_clearance"]})
        self.assertEqual(s["unconnected"]["errors"], 0)

    def test_rules_file_values_have_units(self):
        """KiCad 10 drops the whole .kicad_dru on one value without a unit, silently."""
        import re
        from pcbai.pcb import DRU, FABS, bga_rules, hole_rules, pair_rules
        pairs = [{"kind": "USB", "z_target": 90, "layers": {"F.Cu": {"w": 0.29, "gap": 0.2, "model": "microstrip"}}}]
        text = DRU + hole_rules(FABS["jlcpcb_4layer"]) + pair_rules(pairs) + bga_rules(
            [{"ref": "U1", "footprint": "Package_BGA:TFBGA-100"}], 0.09, {"via": 0.25, "drill": 0.15}, 0.45, 0.2)
        self.assertIn("plated through-hole to copper", text)
        self.assertIn("BGA fan-out under U1", text)
        self.assertEqual(re.findall(r"\((?:min|max|opt) [\d.]+\)", text), [])
        self.assertEqual(text.count("("), text.count(")"))

    def test_cleaner_board_wins(self):
        from pcbai.pcb import PcbReport, _badness
        a, b = PcbReport(Path("a")), PcbReport(Path("b"))
        a.drc = {"violations": {"errors": 0, "warnings": 2}, "unconnected": {"errors": 1, "warnings": 0}}
        b.drc = {"violations": {"errors": 0, "warnings": 0}, "unconnected": {"errors": 0, "warnings": 0}}
        b.warnings = ["/ETH_RX_P//ETH_RX_N: length skew 2.2 mm after matching (guideline 1.25 mm)"]
        self.assertLess(_badness(b), _badness(a))           # an open connection is worse than a skew
        b.warnings = ["/USB_D+//USB_D-: impedance not controlled (0.2 mm to the ground plane on this stack-up)"]
        self.assertEqual(_badness(b)[:3], (0, 0, 0))        # a note, not a fault: no second placement

    def test_fab_rules_sane(self):
        for name, r in FABS.items():
            self.assertGreaterEqual(r["track"], r["min_track"], name)
            self.assertGreater(r["via_diameter"], r["via_drill"], name)
            self.assertGreaterEqual(r["via_drill"], r["min_drill"], name)


HAVE_TOOLS = bool(shutil.which("java")) and (bool(shutil.which("kicad-cli")) or bool(shutil.which("flatpak")))


@unittest.skipUnless(HAVE_TOOLS and Path("tools").exists(), "KiCad + Java + Freerouting needed (slow end-to-end test)")
class TestBoardEndToEnd(unittest.TestCase):
    def test_example_board_is_clean(self):
        from pcbai.design import build_circuit, load_spec
        from pcbai.pcb import build_pcb
        from pcbai.schematic import write_schematic
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            d = build_circuit(load_spec(Path("designs/example/spec.yaml")))
            sch = write_schematic(d.circ, out / "node.kicad_sch")
            rep = build_pcb(d, out, "node", sch, outputs=False)
        for key in ("violations", "unconnected", "parity"):
            self.assertEqual(rep.drc[key]["errors"], 0, (key, rep.drc))
        self.assertGreater(rep.routing["tracks"], 50)
        dp = rep.routing["diff_pairs"][0]
        self.assertTrue(dp["ok"], dp)
        self.assertEqual(dp["chain"], ["J1", "U4", "U1"])
        self.assertLessEqual(abs(dp["skew_mm"]), 1.25)
        self.assertGreater(dp["coupled_mm"], 5)
        # EMI: stitched GND, every signal over a plane; thermal: the buck is cool
        self.assertGreater(rep.routing["stitch_vias"], 20)
        self.assertEqual(rep.routing["return_path_issues"], [])
        self.assertTrue(rep.routing["pour_keepback"])
        self.assertEqual([h.verdict for h in rep.thermal], ["ok"])
        # placement: decoupling, buck input loop, switch node and feedback within their limits
        lay = rep.routing["layout"]
        self.assertTrue({"decoupling", "hot_loop", "switch_node", "feedback"} <= {i["kind"] for i in lay})
        self.assertEqual([i for i in lay if not i["ok"]], [])

    def test_six_layer_board_is_clean(self):
        from pcbai.design import build_circuit, load_spec
        from pcbai.pcb import build_pcb
        from pcbai.schematic import write_schematic
        spec = load_spec(Path("designs/example/spec.yaml"))
        spec["board"]["layers"], spec["fab"], spec["name"] = 6, "jlcpcb_multilayer", "six"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            d = build_circuit(spec)
            sch = write_schematic(d.circ, out / "six.kicad_sch")
            rep = build_pcb(d, out, "six", sch, outputs=False)
        for key in ("violations", "unconnected", "parity"):
            self.assertEqual(rep.drc[key]["errors"], 0, (key, rep.drc))
        self.assertIn("In2.Cu", rep.routing["gnd_poured"] + rep.routing["routing_layers"])

    def test_two_layer_request_is_clean(self):
        from pcbai.design import build_circuit
        from pcbai.pcb import build_pcb
        from pcbai.request import parse_request
        from pcbai.schematic import write_schematic
        req = parse_request("2 layer 40x30 mm logger board, USB-C power, STM32G031K8T6, 24LC256 EEPROM on I2C, "
                            "SWD debug header, 2 M2.5 mounting holes", name="logger")
        self.assertEqual(req.unknown, [])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            d = build_circuit(req.spec)
            sch = write_schematic(d.circ, out / "logger.kicad_sch")
            rep = build_pcb(d, out, "logger", sch, outputs=False)
        for key in ("violations", "unconnected", "parity"):
            self.assertEqual(rep.drc[key]["errors"], 0, (key, rep.drc))


if __name__ == "__main__":
    unittest.main()


class TestViaInPad(unittest.TestCase):
    def test_default_only_on_jlc_six_layers(self):
        from pcbai.pcb import via_in_pad
        self.assertIsNone(via_in_pad({"fab": "jlcpcb_4layer"}, 4))
        v = via_in_pad({"fab": "jlcpcb_multilayer"}, 6)
        self.assertEqual((v["via"], v["drill"]), (0.25, 0.15))
        self.assertIsNone(via_in_pad({"fab": "jlcpcb_multilayer", "fab_options": {"via_in_pad": False}}, 8))
        v = via_in_pad({"fab": "other", "fab_options": {"via_in_pad": {"via_mm": 0.3, "drill_mm": 0.15}}}, 4)
        self.assertEqual((v["via"], v["source"]), (0.3, "spec fab_options"))
        self.assertIsNone(via_in_pad({"fab": "other"}, 8))

    def test_small_vias_kept_under_the_bga(self):
        import re
        from pcbai.pcb import bga_rules
        parts = [{"ref": "U1", "footprint": "Package_BGA:UFBGA-132_7x7mm_Layout12x12_P0.5mm"},
                 {"ref": "U2", "footprint": "Package_SO:SOIC-8"}]
        txt = bga_rules(parts, 0.09, {"via": 0.25, "drill": 0.15}, 0.45, 0.2)
        self.assertIn("!(A.intersectsCourtyard('U1'))", txt)
        self.assertIn("(constraint via_diameter (min 0.45mm))", txt)
        self.assertNotIn("U2", txt)
        for num in re.findall(r"\((?:min|max|opt) ([^)\s]+)\)", txt):
            self.assertTrue(num.endswith("mm"), num)
        self.assertNotIn("via-in-pad", bga_rules(parts, 0.09))

    def test_plan_carries_the_bga_clearance_of_the_rules_file(self):
        # the repair router keeps the same local clearance under a BGA as the rules file allows
        from pcbai.pcb import BGA_CLEARANCE, bga_rules
        parts = [{"ref": "U1", "footprint": "Package_BGA:TFBGA-100_8x8mm_Layout10x10_P0.8mm"}]
        self.assertIn(f"(min {BGA_CLEARANCE:g}mm)", bga_rules(parts, 0.09))
