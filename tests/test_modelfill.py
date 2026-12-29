"""Missing library 3D models: generator-built or placeholder box, footprint repointed."""
import tempfile
import unittest
from pathlib import Path

from pcbai import modelfill
from pcbai.footprint import DEFAULT_GENERATOR_DIR
from pcbai.kicadlib import footprint_index, model_dir

try:
    import cadquery  # noqa: F401
    HAVE_CQ = True
except ImportError:
    HAVE_CQ = False

BOARD = '''(kicad_pcb
  (footprint "Connector_RJ:RJ45_Hanrun_HR911105A_Horizontal" (layer "F.Cu")
    (property "Reference" "J2" (at 0 0 0))
    (model "${KICAD10_3DMODEL_DIR}/Connector_RJ.3dshapes/RJ45_Hanrun_HR911105A_Horizontal.step"))
  (footprint "Package_DFN_QFN:VQFN-16-1EP_3x3mm_P0.5mm_EP1.68x1.68mm" (layer "F.Cu")
    (property "Reference" "U2" (at 0 0 0))
    (model "${KICAD10_3DMODEL_DIR}/Package_DFN_QFN.3dshapes/VQFN-16-1EP_3x3mm_P0.5mm_EP1.68x1.68mm.step"))
  (footprint "Resistor_SMD:R_0402_1005Metric" (layer "F.Cu")
    (property "Reference" "R1" (at 0 0 0))
    (model "${KICAD10_3DMODEL_DIR}/Resistor_SMD.3dshapes/R_0402_1005Metric.step"))
)
'''
HAVE_LIB = model_dir() is not None and "Connector_RJ:RJ45_Hanrun_HR911105A_Horizontal" in footprint_index()


class TestParse(unittest.TestCase):
    def test_model_users(self):
        u = modelfill.model_users(BOARD)
        self.assertEqual(len(u), 3)
        path = "${KICAD10_3DMODEL_DIR}/Connector_RJ.3dshapes/RJ45_Hanrun_HR911105A_Horizontal.step"
        self.assertEqual(u[path], ("Connector_RJ:RJ45_Hanrun_HR911105A_Horizontal", ["J2"]))

    def test_fab_extent(self):
        mod = '''(fp_line (start -1.5 -1.5) (end 1.5 -1.5) (stroke (width 0.1)) (layer "F.Fab"))
                 (fp_line (start 1.5 -1.5) (end 1.5 1.5) (layer "F.Fab"))
                 (fp_line (start -2 -2) (end 2 2) (layer "F.CrtYd"))'''
        self.assertEqual(modelfill.fab_extent(mod), (-1.5, -1.5, 1.5, 1.5))

    def test_no_lead_names(self):
        for n in ("VQFN-16-1EP_3x3mm", "Sensirion_DFN-4-1EP_1.5x1.5mm", "WSON-8", "LGA-12"):
            self.assertTrue(modelfill.NO_LEAD_RE.search(n), n)
        self.assertFalse(modelfill.NO_LEAD_RE.search("RJ45_Hanrun_HR911105A_Horizontal"))


@unittest.skipUnless(HAVE_LIB and HAVE_CQ, "KiCad libraries or cadquery not installed")
class TestFill(unittest.TestCase):
    def test_fill(self):
        with tempfile.TemporaryDirectory() as tmp:
            pcb = Path(tmp) / "b.kicad_pcb"
            lib = model_dir()
            text = BOARD
            if not (lib / "Connector_RJ.3dshapes/RJ45_Hanrun_HR911105A_Horizontal.step").exists():
                pcb.write_text(text)
                saved = dict(modelfill.KNOWN_HEIGHTS)
                modelfill.KNOWN_HEIGHTS.clear()
                try:                         # no height anywhere: ask for one
                    r = modelfill.fill(pcb, {}, generator_dir=Path(tmp) / "none")
                finally:
                    modelfill.KNOWN_HEIGHTS.update(saved)
                self.assertTrue(any("RJ45" in w and "height" in w for w in r.warnings), r.warnings)
                r = modelfill.fill(pcb, {"J2": 13.5}, generator_dir=Path(tmp) / "none")
                self.assertEqual(r.made["RJ45_Hanrun_HR911105A_Horizontal"], "box 13.5 mm")
                step = Path(tmp) / "pcbai_lib/Connector_RJ.3dshapes/RJ45_Hanrun_HR911105A_Horizontal.step"
                self.assertTrue(step.exists())
                from pcbai.model3d import step_box
                box = step_box(step)[0]
                self.assertAlmostEqual(box.zmax - box.zmin, 13.5, places=2)
                out = pcb.read_text()
                self.assertIn('(model "${KIPRJMOD}/pcbai_lib/Connector_RJ.3dshapes/RJ45_Hanrun', out)
                self.assertIn("${KICAD10_3DMODEL_DIR}/Resistor_SMD.3dshapes/R_0402", out)   # present: untouched

    def test_known_height_from_datasheet(self):
        with tempfile.TemporaryDirectory() as tmp:
            pcb = Path(tmp) / "b.kicad_pcb"
            if (model_dir() / "Connector_RJ.3dshapes/RJ45_Hanrun_HR911105A_Horizontal.step").exists():
                self.skipTest("the installed library has this model")
            pcb.write_text(BOARD)
            r = modelfill.fill(pcb, {}, generator_dir=Path(tmp) / "none")
            self.assertEqual(r.made["RJ45_Hanrun_HR911105A_Horizontal"], "box 13.3 mm")
            self.assertFalse([w for w in r.warnings if "RJ45" in w], r.warnings)
            self.assertTrue(any("datasheet" in n for n in r.notes), r.notes)

    @unittest.skipUnless((DEFAULT_GENERATOR_DIR / "src/generators/generate.py").is_file(), "generator not fetched")
    def test_generator_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            pcb = Path(tmp) / "b.kicad_pcb"
            pcb.write_text(BOARD)
            name = "VQFN-16-1EP_3x3mm_P0.5mm_EP1.68x1.68mm"
            if (model_dir() / f"Package_DFN_QFN.3dshapes/{name}.step").exists():
                self.skipTest("the installed library has this model")
            r = modelfill.fill(pcb, {"J2": 13.5})
            self.assertEqual(r.made[name], "generator")
            from pcbai.model3d import check_model
            c = check_model(Path(tmp) / f"pcbai_lib/Package_DFN_QFN.3dshapes/{name}.step",
                            footprint_index()[f"Package_DFN_QFN:{name}"])
            self.assertTrue(c.ok, c.problems)
            self.assertEqual([round(v, 1) for v in c.box.size], [3.0, 3.0, 1.0])


if __name__ == "__main__":
    unittest.main()
