"""Assembly files (JLCPCB format) and the mechanical check of the board STEP."""
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pcbai.assembly import write_jlc

try:
    import cadquery as cq
    HAVE_CQ = True
except ImportError:
    HAVE_CQ = False


def _row(ref, x, y, **kw):
    r = {"ref": ref, "value": kw.pop("value", "100n"), "footprint": kw.pop("footprint", "C_0402_1005Metric"),
         "side": "top", "x": x, "y": y, "rot": 0.0, "body": [x, y], "pad_centre": [x, y],
         "courtyard": [x - 1, y - 0.5, x + 1, y + 0.5], "pin1": [x - 0.5, y], "pin1_name": "1",
         "smd": True, "tht": False, "pads": 2, "no_pos": False, "no_bom": False, "dnp": False}
    r.update(kw)
    return r


class TestJlcFiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fab = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _read(self, name):
        with (self.fab / name).open(encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    def test_files_and_frames(self):
        rows = [_row("C1", 110.0, 120.0), _row("C2", 112.0, 120.0),
                # through-hole header: anchor is pin 1, body centre 2.54 mm away
                _row("J1", 130.0, 110.0, value="Conn_01x02", footprint="PinHeader_1x02_P2.54mm_Vertical",
                     smd=False, tht=True, body=[130.0, 111.27]),
                _row("FID1", 101.0, 101.0, pads=1, footprint="Fiducial"),
                _row("H1", 103.0, 103.0, pads=1, smd=False, tht=True, footprint="MountingHole_3.2mm_M3_Pad")]
        parts = {"C1": SimpleNamespace(ref="C1", value="100n", footprint="Capacitor_SMD:C_0402_1005Metric",
                                       fields={"LCSC": "C1525"}, in_bom=None),
                 "C2": SimpleNamespace(ref="C2", value="100n", footprint="Capacitor_SMD:C_0402_1005Metric",
                                       fields={}, in_bom=None),
                 "J1": SimpleNamespace(ref="J1", value="Conn_01x02", footprint="x", fields={}, in_bom=None)}
        pos = self.fab / "b-pos.csv"
        pos.write_text("Ref,Val,Package,PosX,PosY,Rot,Side\n"
                       '"C1","100n","C_0402",110.0,-120.0,90.0,top\n'
                       '"C2","100n","C_0402",112.0,-120.0,0.0,top\n'
                       '"J1","Conn","PinHeader",130.0,-110.0,0.0,top\n', encoding="utf-8")
        a = write_jlc(rows, SimpleNamespace(parts=parts), self.fab, "b", {"rotations": {"^C_0402": 180}}, pos)
        cpl = {r["Designator"]: r for r in self._read("b-cpl-jlc.csv")}
        self.assertEqual(set(cpl), {"C1", "C2", "J1"})                # no fiducials or holes
        self.assertEqual(cpl["C1"]["Mid Y"], "-120.0000mm")           # the Gerbers' frame: y up
        self.assertEqual(cpl["C1"]["Rotation"], "270")                # KiCad's 90 + the 180 correction
        self.assertEqual(cpl["J1"]["Mid Y"], "-111.2700mm")           # body centre, not pin 1
        bom = self._read("b-bom-jlc.csv")
        c = [r for r in bom if r["Designator"] in ("C1", "C2")]
        self.assertEqual(len(c), 2)                                   # different stock numbers: two lines
        self.assertIn({"Comment": "100n", "Designator": "C1", "Footprint": "C_0402_1005Metric",
                       "LCSC Part #": "C1525"}, bom)
        self.assertEqual(a.no_stock, ["C2", "J1"])
        self.assertEqual(a.mismatch, [])
        self.assertEqual((a.smd, a.tht), (2, 1))

    def test_lcsc_rules_and_off_centre(self):
        rows = [_row("C1", 110.0, 120.0), _row("U1", 120.0, 120.0, value="X", footprint="SOIC-8", pads=8,
                                                body=[121.0, 120.0])]
        parts = {r: SimpleNamespace(ref=r, value=v, footprint=f, fields={}, in_bom=None)
                 for r, v, f in (("C1", "100n", "Capacitor_SMD:C_0402_1005Metric"), ("U1", "X", "SOIC-8"))}
        a = write_jlc(rows, SimpleNamespace(parts=parts), self.fab, "b", {"lcsc": {"100n/0402": "C1525",
                                                                                 "U1": "C999"}})
        self.assertEqual(a.no_stock, [])
        self.assertEqual(a.off_centre, [("U1", 1.0)])
        self.assertTrue(a.warnings)

    def test_assembly_map(self):
        from pcbai.assembly import assembly_map, polarized
        self.assertFalse(polarized(_row("C1", 0, 0)))
        self.assertTrue(polarized(_row("D1", 0, 0, footprint="D_SOD-123")))
        self.assertTrue(polarized(_row("C9", 0, 0, footprint="CP_Elec_5x5.4mm")))
        self.assertTrue(polarized(_row("U1", 0, 0, pads=8)))
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib not installed")
        png = assembly_map([_row("C1", 110.0, 120.0), _row("U1", 120.0, 110.0, pads=8, side="bottom")],
                           {"width": 40, "height": 30}, self.fab / "a.png")
        self.assertTrue(png.exists() and png.stat().st_size > 1000)


@unittest.skipUnless(HAVE_CQ, "cadquery not installed")
class TestMechanical(unittest.TestCase):
    """A 40 x 30 mm board (dielectric 1.5 mm, stack-up 1.6) with a 6 mm part and a 1 mm part."""
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        asm = cq.Assembly(name="b")
        asm.add(cq.Workplane().box(40, 30, 1.5, centered=False).translate((100, -130, 0)), name="b_PCB")
        asm.add(cq.Workplane().box(4, 4, 6, centered=False).translate((110, -120, 1.6)), name="J1")
        asm.add(cq.Workplane().box(1, 0.5, 1, centered=False).translate((120, -115, 1.6)), name="C1")
        cls.step = d / "b.step"
        asm.export(str(cls.step))
        # a lid 5 mm above the board top, 2 mm thick, over the whole board
        lid = cq.Workplane().box(60, 50, 2, centered=False).translate((-10, -10, 1.6 + 5))
        cls.encl = d / "lid.step"
        cq.exporters.export(lid, str(cls.encl))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_heights_and_missing_models(self):
        from pcbai.mechanical import check
        m = check(self.step, {"J1": "top", "C1": "top", "U9": "top", "FID1": "top"}, {"max_height_top_mm": 5})
        self.assertAlmostEqual(m.heights["J1"][1], 6.0, places=2)
        self.assertAlmostEqual(m.heights["C1"][1], 1.0, places=2)
        self.assertEqual(m.no_model, ["U9"])                          # fiducials have no body
        self.assertEqual(len(m.problems), 1)
        self.assertIn("J1 6.0 mm", m.problems[0])

    def test_enclosure(self):
        from pcbai.mechanical import check
        m = check(self.step, {"J1": "top", "C1": "top"}, {"enclosure": str(self.encl), "board_at_mm": [0, 0, 0],
                                                            "clearance_mm": 0.5})
        self.assertEqual([h[0] for h in m.enclosure["hits"]], ["J1"])   # 6 mm part into a lid 5 mm up
        self.assertTrue(m.problems)
        m = check(self.step, {"J1": "top", "C1": "top"}, {"enclosure": str(self.encl), "board_at_mm": [0, 0, -1.3]})
        self.assertEqual(m.enclosure["hits"], [])
        self.assertEqual([c[0] for c in m.enclosure["close"]], ["J1"])  # 0.3 mm under the lid


if __name__ == "__main__":
    unittest.main()
