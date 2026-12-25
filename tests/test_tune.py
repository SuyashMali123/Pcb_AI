"""Length groups: planned from recipes and the spec; serpentine geometry adds what it says."""
import math
import unittest

from pcbai.kicadlib import symbol_dir

HAVE_LIBS = symbol_dir() is not None


def _diffpair():
    from tests.test_placement_rules import _import
    return _import("diffpair")


def _length(pts):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


class TestBumps(unittest.TestCase):
    def test_serpentine_adds_need(self):
        dp = _diffpair()
        a, b = (0.0, 0.0), (12.0, 0.0)
        for amp in (0.4, 1.0, 2.0):
            cap = dp._bump_capacity(12.0, amp, 0.2, 0.5)
            need = min(3.0, cap)
            pts = dp._bumps(a, b, 1.0, need, 0.2, 0.5, amps=(amp,))
            self.assertIsNotNone(pts)
            self.assertAlmostEqual(_length(pts) - 12.0, need, places=3)
            self.assertEqual((pts[0], pts[-1]), (a, b))
            self.assertTrue(all(-1e-9 <= p[1] <= amp + 1e-9 for p in pts))      # one side, within amplitude

    def test_too_short(self):
        dp = _diffpair()
        self.assertIsNone(dp._bumps((0, 0), (1.0, 0), 1.0, 2.0, 0.2, 0.5, amps=(0.4,)))


@unittest.skipUnless(HAVE_LIBS, "KiCad libraries not installed")
class TestPlan(unittest.TestCase):
    def test_rmii_and_spec_groups(self):
        from pcbai.design import build_circuit
        from pcbai.pcb import length_groups
        from tests.test_ethernet import _spec
        spec = dict(_spec("lan_node", "STM32F407VGT6", "LAN8720A-CP-TR", "Ethernet PHY"), length_groups=[{"name": "bus", "nets": ["ETH_MDC", "ETH_MDIO", "NOPE"],
                                              "tolerance_mm": 2}])
        d = build_circuit(spec)
        groups = {g["name"]: g for g in length_groups(d, {n: n for n in d.circ.nets})}
        self.assertEqual(set(groups["RMII TX"]["nets"]), {"ETH_TXD0", "ETH_TXD1", "ETH_TX_EN"})
        self.assertEqual(set(groups["RMII RX"]["nets"]), {"ETH_RXD0", "ETH_RXD1", "ETH_CRS_DV"})
        self.assertEqual(groups["bus"]["nets"], ["ETH_MDC", "ETH_MDIO"])        # unknown nets dropped
        self.assertEqual(groups["bus"]["tolerance_mm"], 2.0)


if __name__ == "__main__":
    unittest.main()
