import unittest
from pathlib import Path

from pcbai.kicadlib import symbol_dir
from pcbai.thermal import estimate_rail_current, junction_temp, ldo_ok, theta_ja

HAVE_LIBS = symbol_dir() is not None


class TestThermal(unittest.TestCase):
    def test_theta_ja_by_package(self):
        self.assertEqual(theta_ja("Package_TO_SOT_SMD:SOT-23-5", 4), 200)
        self.assertEqual(theta_ja("Package_TO_SOT_SMD:SOT-23-5", 2), 280)          # 2 layers: x1.4
        self.assertEqual(theta_ja("Package_DFN_QFN:VQFN-16-1EP_3x3mm_P0.5mm_EP1.68x1.68mm", 4), 45)
        self.assertEqual(theta_ja("Package_TO_SOT_SMD:SOT-223-3_TabPin2", 4), 60)

    def test_ldo_limits(self):
        # 5 V -> 3.3 V in SOT-23-5 on 2 layers: fine at 80 mA, far too hot at 300 mA
        self.assertTrue(ldo_ok(5.0, 3.3, 0.08, "SOT-23-5", 2))
        self.assertFalse(ldo_ok(5.0, 3.3, 0.3, "SOT-23-5", 2))
        self.assertAlmostEqual(junction_temp(0.51, "SOT-23-5", 2), 40 + 0.51 * 280)

    def test_estimated_load(self):
        parts = [{"role": "MCU"}, {"role": "I2C EEPROM"}, {"role": "3.3 V LDO"}, {"role": "USB-C receptacle"}]
        self.assertAlmostEqual(estimate_rail_current({"parts": parts}), (0.05 + 0.005) * 1.5, delta=0.001)

    @unittest.skipUnless(HAVE_LIBS, "KiCad libraries not installed")
    def test_example_buck(self):
        from pcbai.design import build_circuit, load_spec
        from pcbai.thermal import regulator_heat
        d = build_circuit(load_spec(Path("designs/example/spec.yaml")))
        (h,) = regulator_heat(d, layers=4)
        self.assertEqual((h.ref, h.kind, h.current_a, h.current_estimated), ("U2", "buck", 1.0, False))
        self.assertAlmostEqual(h.loss_w, 3.3 * (1 / 0.88 - 1) * 0.7, places=3)
        self.assertEqual(h.verdict, "ok")


if __name__ == "__main__":
    unittest.main()
