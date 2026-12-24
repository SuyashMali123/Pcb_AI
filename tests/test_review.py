import tempfile
import unittest
from pathlib import Path

from pcbai.kicadlib import symbol_dir

HAVE_LIBS = symbol_dir() is not None


@unittest.skipUnless(HAVE_LIBS, "KiCad libraries not installed")
class TestReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pcbai.design import build_circuit, load_spec
        from pcbai.pcb import make_plan
        cls.d = build_circuit(load_spec(Path("designs/example/spec.yaml")))
        cls.plan = make_plan(cls.d, Path(tempfile.mkdtemp()), "t")

    def report(self, **routing):
        from pcbai.pcb import PcbReport
        from pcbai.thermal import regulator_heat
        clean = {"errors": 0, "warnings": 0, "types": []}
        rep = PcbReport(Path("t.kicad_pcb"), plan=self.plan,
                        drc={k: dict(clean) for k in ("violations", "unconnected", "parity", "footprint_internal")})
        rep.thermal = regulator_heat(self.d, 4)
        rep.routing = {"stitch_vias": 40, "return_path_issues": [], **routing}
        return rep

    def test_clean_board(self):
        from pcbai.review import PASS, checks
        rows = {label: res for label, res, _d in checks(self.d, self.report(), 0, 0, True)}
        self.assertTrue(all(res == PASS for res in rows.values()), rows)
        self.assertIn("Decoupling: a capacitor on every IC supply", rows)
        self.assertIn("ESD protection at external connectors", rows)
        self.assertIn("Thermal U2 TPS62130", rows)

    def test_problems_show(self):
        from pcbai.review import FAIL, WARN, checks, write_review
        rep = self.report(return_path_issues=[{"net": "/I2C_SCL", "gap_mm": 3.0, "max_gap_mm": 3.0, "at": [1, 2]}])
        rep.drc["unconnected"] = {"errors": 2, "warnings": 0, "types": ["error:unconnected_items"]}
        rows = {label: res for label, res, _d in checks(self.d, rep, 1, 0, True)}
        self.assertEqual(rows["ERC (schematic electrical rules)"], FAIL)
        self.assertEqual(rows["DRC: every connection routed"], FAIL)
        self.assertEqual(rows["Return path: signals over an unbroken plane"], WARN)
        with tempfile.TemporaryDirectory() as tmp:
            text = write_review(self.d, rep, Path(tmp) / "r.md", erc_errors=1).read_text()
        self.assertIn("NOT READY", text)
        self.assertIn("## Needs a human look", text)
        self.assertIn("I2C_SCL 3.0 mm", text)


if __name__ == "__main__":
    unittest.main()
