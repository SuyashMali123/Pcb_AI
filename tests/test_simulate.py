"""Board simulation: heat spreading solver and the loop-emission estimate."""
import math
import unittest

import numpy as np

from pcbai import simulate as sm


class TestHeat(unittest.TestCase):
    def test_energy_balance_and_symmetry(self):
        kt = sm.copper_kt(4, {"F.Cu": 0.5, "In1.Cu": 0.95, "In2.Cu": 0.95, "B.Cu": 0.5})
        T = sm.solve_heat(40.5, 40.5, kt, [(20.25, 20.25, 1.0)], tol=1e-7)   # 81 cells, source centred
        a = sm.CELL_MM * 1e-3
        lost = float((2 * sm.H_FILM * a * a * T).sum())
        self.assertAlmostEqual(lost, 1.0, delta=0.02)               # all the heat leaves the faces
        self.assertAlmostEqual(float(T[10, 40]), float(T[70, 40]), delta=1e-3)   # symmetric
        self.assertGreater(float(T.max()), float(T.mean()) * 1.5)   # a hot spot over the source

    def test_more_copper_spreads_better(self):
        thin = sm.copper_kt(2, {"F.Cu": 0.1, "B.Cu": 0.1})
        thick = sm.copper_kt(4, {"F.Cu": 0.6, "In1.Cu": 0.95, "In2.Cu": 0.95, "B.Cu": 0.6})
        t1 = sm.solve_heat(40.0, 30.0, thin, [(20.0, 15.0, 0.5)]).max()
        t2 = sm.solve_heat(40.0, 30.0, thick, [(20.0, 15.0, 0.5)]).max()
        self.assertLess(t2, t1)

    def test_thermal_map_verdict(self):
        plan = {"board": {"width": 30, "height": 20, "layers": 2}}
        sim = {"parts": {"U1": [15.0, 10.0]}, "cover": {"F.Cu": 0.4, "B.Cu": 0.8}}
        hot = sm.thermal_map(plan, sim, {"U1": 3.0}, 40.0)
        cool = sm.thermal_map(plan, sim, {"U1": 0.1}, 40.0)
        self.assertEqual(hot["verdict"], "error")
        self.assertEqual(cool["verdict"], "ok")
        self.assertEqual(cool["parts"]["U1"]["watts"], 0.1)


class TestEmission(unittest.TestCase):
    def test_ott_loop_formula(self):
        # 10 cm^2 loop, 1 mA at 100 MHz, 3 m: 2.63e-14 * f^2 * A * I / r = 87.7 uV/m
        self.assertAlmostEqual(sm.loop_field_dbuv(100e6, 1e-3, 1e-3), 20 * math.log10(87.7), delta=0.05)

    def test_limits(self):
        self.assertEqual(sm.cispr_limit(100e6), 40.0)
        self.assertEqual(sm.cispr_limit(500e6), 47.0)
        self.assertIsNone(sm.cispr_limit(10e6))

    def test_bigger_loop_less_margin(self):
        small = sm.buck_emission(2.5e6, 1.0, 0.66, 1e-6)
        big = sm.buck_emission(2.5e6, 1.0, 0.66, 100e-6)
        self.assertAlmostEqual(small["margin_db"] - big["margin_db"], 40.0, delta=0.1)   # 20 log10(100)
        self.assertTrue(30 <= small["f_mhz"] <= 1000)


if __name__ == "__main__":
    unittest.main()
