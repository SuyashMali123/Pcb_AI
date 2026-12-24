"""Pure geometry rules of the placer and checks (no KiCad needed: pcbnew is stubbed)."""
import sys
import types
import unittest
from pathlib import Path

SIDE = Path(__file__).resolve().parents[1] / "pcbai" / "kicad_side"


def _import(name):
    if "pcbnew" not in sys.modules or not hasattr(sys.modules["pcbnew"], "LoadBoard"):
        stub = types.ModuleType("pcbnew")
        stub.FromMM = lambda v: int(v * 1e6)
        stub.ToMM = lambda v: v / 1e6
        stub.__getattr__ = lambda attr: 0          # constants used at import time
        sys.modules.setdefault("pcbnew", stub)
    if str(SIDE) not in sys.path:
        sys.path.insert(0, str(SIDE))
    return __import__(name)


class TestMatingSide(unittest.TestCase):
    def setUp(self):
        self.lc = _import("layout_check")

    def test_terminal_block(self):
        # Phoenix PT 1,5/3-H at 0 deg: pins in a row on y=0, body -3.65..5.04: wires enter at +y
        pads = [(0, 0), (3.5, 0), (7, 0)]
        self.assertEqual(self.lc.mating_side((-2.29, -3.65, 9.29, 5.04), pads), "bottom")

    def test_right_angle_header(self):
        pads = [(0, 0), (0, 2.54), (0, 5.08), (0, 7.62)]
        self.assertEqual(self.lc.mating_side((-1.81, -1.81, 10.59, 9.44), pads), "right")

    def test_vertical_header_has_none(self):
        pads = [(0, 0), (0, 2.54), (0, 5.08), (0, 7.62)]
        self.assertIsNone(self.lc.mating_side((-1.81, -1.81, 1.81, 9.44), pads))


class TestPairOrder(unittest.TestCase):
    def setUp(self):
        self.b = _import("board")

    def test_facing_parts(self):
        # A's pins on its right side (P above N), B's on its left side facing A
        self.assertFalse(self.b.pair_flips(((1, 0), (1, 1)), (0, 0.5), ((4, 0), (4, 1)), (5, 0.5)))
        self.assertTrue(self.b.pair_flips(((1, 0), (1, 1)), (0, 0.5), ((4, 1), (4, 0)), (5, 0.5)))

    def test_rotation_keeps_handedness(self):
        # B turned half round (pins facing away): the pair goes round it, arriving from the
        # east, so the order that works is the mirror of the facing case
        a = (((1, 0), (1, 1)), (0, 0.5))
        self.assertTrue(self.b.pair_flips(*a, ((6, 0), (6, 1)), (5, 0.5)))
        self.assertFalse(self.b.pair_flips(*a, ((6, 1), (6, 0)), (5, 0.5)))

    def test_pins_in_a_row_on_a_connector(self):
        # connector pins on its back edge (body centre further in): pair leaves upwards with P
        # on the left; the part above takes it with P on the same (west) side
        self.assertFalse(self.b.pair_flips(((0, 0), (2, 0)), (1, 3), ((0, -6), (2, -6)), (1, -7)))
        self.assertTrue(self.b.pair_flips(((0, 0), (2, 0)), (1, 3), ((2, -6), (0, -6)), (1, -7)))


class TestCut(unittest.TestCase):
    def test_cut(self):
        d = _import("diffpair")
        self.assertEqual(d._cut([(0, 0), (3, 0), (3, 2)], 1.2, -1)[-1], (3.0, 0.8))
        self.assertAlmostEqual(d._cut([(0, 0), (3, 0), (3, 2)], 1.2, 0)[0][0], 1.2)
        self.assertIsNone(d._cut([(0, 0), (1, 0)], 1.2, 0))


if __name__ == "__main__":
    unittest.main()
