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


    def test_rise_spots_move_away_from_partner(self):
        d = _import("diffpair")
        spots = d.PairRouter._rise_spots((0.0, 0.0), (0.0, 1.0), (1.0, 0.0), 0.45)
        self.assertEqual(spots[0], (0.0, 0.0))                 # its own end first
        self.assertTrue(all(y >= 0 for _x, y in spots))        # never towards the partner line
        self.assertTrue(all(x >= 0 for x, _y in spots))        # never back towards the part
        self.assertIn((0.0, 0.5), spots)


class TestRepairGaps(unittest.TestCase):
    def test_every_island_pair_nearest_first(self):
        rp = _import("repair")
        pad = lambda x, y: ("pad", {0}, None, (x, y))
        isl = [[pad(0.0, 0.0)], [pad(1.0, 0.0)], [pad(5.0, 0.0), ("track", {0}, None, (5.0, 0.0), (3.0, 0.0))]]
        gaps = rp._gaps(isl)
        # 0-1: 1.0; 1-2: 2.0 (to the track end at x=3); 0-2: 3.0
        self.assertEqual([(g[1], g[2]) for g in gaps], [(0, 1), (1, 2), (0, 2)])
        self.assertEqual([round(g[0], 3) for g in gaps], [1.0, 2.0, 3.0])
        self.assertEqual(rp._closest(isl)[1:3], (0, 1))


class TestThroughHoleEnd(unittest.TestCase):
    def test_is_pth(self):
        from unittest import mock
        d = _import("diffpair")
        pth = 1

        class Pad:
            def __init__(self, a):
                self.a = a

            def GetAttribute(self):
                return self.a
        with mock.patch.object(d, "pcbnew", types.SimpleNamespace(PAD_ATTRIB_PTH=pth)):
            self.assertTrue(d.PairRouter.is_pth({"pads": [Pad(pth), Pad(pth)]}))
            self.assertFalse(d.PairRouter.is_pth({"pads": [Pad(pth), Pad(pth + 1)]}))
            self.assertFalse(d.PairRouter.is_pth({"pads": []}))


class _FakePart:
    """Just enough of board.Part: two pads at +-0.48 mm along x (rot 0) or y (rot 90)."""
    def __init__(self, ref, n=2, rot=0, x=0.0, y=0.0):
        self.ref, self.n_pads, self.rot, self.x, self.y, self.placed = ref, n, rot, x, y, True
        self.geo = {r: (None, {"1": None, "2": None}) for r in (0, 90, 180, 270)}

    def pad(self, num, x=None, y=None, rot=None):
        x, y, rot = self.x if x is None else x, self.y if y is None else y, self.rot if rot is None else rot
        s = -0.48 if num == "1" else 0.48
        s = -s if rot in (180, 270) else s
        return (x + s, y) if rot in (0, 180) else (x, y + s)

    def box(self, x=None, y=None, rot=None):
        x, y, rot = self.x if x is None else x, self.y if y is None else y, self.rot if rot is None else rot
        return (x - 0.95, y - 0.5, x + 0.95, y + 0.5) if rot in (0, 180) else (x - 0.5, y - 0.95, x + 0.5, y + 0.95)


class TestSeriesPairs(unittest.TestCase):
    def _placer(self, pad_net, parts):
        b = _import("board")
        pl = b.Placer.__new__(b.Placer)
        pl.plan = {"diff_pairs": [{"p": "RX_P", "n": "RX_N"}]}
        pl.parts, pl.pad_net, pl.obstacles = parts, pad_net, []
        pl.area = (-50, -50, 50, 50)
        pl.net_parts = {}
        for (ref, _n), net in pad_net.items():
            pl.net_parts.setdefault(net, set()).add(ref)
        return b, pl

    def test_mates_pair_series_caps_not_terminations(self):
        pad_net = {("C1", "1"): "RX_P", ("C1", "2"): "RD_P", ("C2", "1"): "RX_N", ("C2", "2"): "RD_N",
                   ("R1", "1"): "RX_P", ("R1", "2"): "RXT", ("R2", "1"): "RX_N", ("R2", "2"): "RXT"}
        parts = {r: _FakePart(r) for r in ("C1", "C2", "R1", "R2")}
        b, pl = self._placer(pad_net, parts)
        m = pl.series_mates()
        self.assertEqual(m["C1"]["mate"], "C2")
        self.assertEqual(m["C1"]["pins"], {"1": "1", "2": "2"})
        self.assertNotIn("R1", m)                          # both ends on RXT: a termination, not in line
        self.assertEqual(b._mate_key("/ETH_RD_P"), b._mate_key("/ETH_RD_N"))
        self.assertNotEqual(b._mate_key("/ETH_RD_P"), b._mate_key("/ETH_RXT"))

    def test_twin_sits_beside_pins_level(self):
        parts = {"C1": _FakePart("C1"), "C2": _FakePart("C2")}
        b, pl = self._placer({}, parts)
        pl.free = lambda box, extra=None: True
        c, x, y, rot = pl._twin_spot(parts["C1"], 0.0, 0.0, 0, (parts["C2"], {"1": "1", "2": "2"}), [], True, [])
        self.assertEqual((x, rot), (0.0, 0))               # straight across, same orientation
        self.assertGreaterEqual(abs(y), 1.0)               # clear of the first part's courtyard

    def test_lane_in_front_of_pair_pins(self):
        class U(_FakePart):
            def pad(self, num, x=None, y=None, rot=None):
                return {"1": (-4.0, -0.25), "2": (-4.0, 0.25)}[num]

            def box(self, x=None, y=None, rot=None):
                return (-5.0, -5.0, 5.0, 5.0)
        u = U("U1", n=48)
        u.geo = {r: (None, {"1": None, "2": None}) for r in (0, 90, 180, 270)}
        b, pl = self._placer({("U1", "1"): "RX_P", ("U1", "2"): "RX_N"}, {"U1": u})
        (lane, nets), = pl.pair_lanes()
        self.assertEqual(nets, {"RX_P", "RX_N"})
        self.assertAlmostEqual(lane[0], -5.0 - b.LANE_MM)  # out from the left side, where the pins are
        self.assertAlmostEqual(lane[2], -4.0)
        # beside the outer pins: half the pair's track plus the clearance (0.1 + 0.15 here)
        pl.plan = {"diff_pairs": [{"p": "RX_P", "n": "RX_N", "w": 0.2}], "rules": {"clearance": 0.15}}
        (lane, _n), = pl.pair_lanes()
        self.assertAlmostEqual(lane[1], -0.25 - 0.25)
        self.assertAlmostEqual(lane[3], 0.25 + 0.25)

    def test_decap_fits_between_two_pair_lanes(self):
        b = _import("board")
        # a 0402 courtyard (1.9 x 1.0) whose pads end 0.2 inside it: copper 0.6 tall
        cap = (-0.95, -0.5, 0.95, 0.5)
        tx_lane, rx_lane = (-10.0, -1.48, 0.0, -0.48), (-10.0, 0.48, 0.0, 1.48)    # 0.96 mm apart
        self.assertTrue(b.overlaps(cap, tx_lane, 0.0))                       # by courtyard: no fit
        self.assertFalse(b.overlaps(b._copper(cap), tx_lane, 0.0))           # by copper: fits
        self.assertFalse(b.overlaps(b._copper(cap), rx_lane, 0.0))

    def test_decap_spots_straight_out_from_its_pin(self):
        class U(_FakePart):
            def pad(self, num, x=None, y=None, rot=None):
                return {"1": (-4.0, 0.5), "2": (-4.0, 1.0)}[num]

            def box(self, x=None, y=None, rot=None):
                return (-5.0, -5.0, 5.0, 5.0)

            def center(self, x=None, y=None, rot=None):
                return (0.0, 0.0)
        u = U("U1", n=48)
        b, pl = self._placer({}, {"U1": u, "C1": _FakePart("C1")})
        spots = pl.pin_spots(pl.parts["C1"], [((-4.0, 1.0), "1", 2.0)], ["U1"])
        self.assertIn((round(-5.0 - b.SPACING - 0.02 - 0.95, 6), 1.0), [(round(x, 6), round(y, 6)) for x, y in spots])
        self.assertTrue(all(x < -5.0 - b.SPACING for x, _y in spots))       # clear of the IC's courtyard
        self.assertEqual(pl.pin_spots(pl.parts["C1"], [((-4.0, 1.0), "1", 1.0)], ["U1"]), [])   # not a decap target


class TestEscapeBands(unittest.TestCase):
    """Crowded placement keeps the way out of each fine-pitch pin free of other nets' parts."""
    def _placer(self):
        b = _import("board")

        class U(_FakePart):                    # three pins on the left side, 0.5 mm pitch, pointing left
            def pad(self, num, x=None, y=None, rot=None):
                return self.geo[0][1][num]

            def center(self, x=None, y=None, rot=None):
                return (0.0, 0.0)
        u = U("U1", n=48)
        u.geo = {r: (None, {"1": (-4.0, -0.5), "2": (-4.0, 0.0), "3": (-4.0, 0.5)}) for r in (0, 90, 180, 270)}
        u.pext = {r: {n: (0.44, 0.125) for n in "123"} for r in (0, 90, 180, 270)}
        pl = b.Placer.__new__(b.Placer)
        pl.plan = {"rules": {"track": 0.2, "clearance": 0.15}}
        pl.parts = {"U1": u}
        pl.pad_net = {("U1", "1"): "A", ("U1", "2"): "B", ("U1", "3"): "GND"}
        return b, pl

    def test_band_per_other_signal_pin(self):
        b, pl = self._placer()
        (whole, bands), = pl.escape_bands({"A"})
        self.assertEqual(len(bands), 1)                      # A is the part's own net, GND has its via
        x0, y0, x1, y1 = bands[0]
        self.assertAlmostEqual(x1, -4.44)                    # from the pad tip
        self.assertAlmostEqual(x0, -4.44 - b.ESCAPE_PLACE_MM)
        self.assertAlmostEqual(y1 - y0, 2 * (0.1 + 0.15))    # a track and its clearance each side

    def test_decap_may_sit_on_its_own_pin(self):
        b, pl = self._placer()
        (_w, (band,)), = pl.escape_bands({"A"}, narrow=True)
        cap = (-6.0, -0.5 - 0.28, -5.0, -0.5 + 0.28)         # 0402 (pads 0.56 across) in line with pin 1
        self.assertFalse(b.overlaps(cap, band, 0.0))         # fits beside pin 2's band at 0.5 mm pitch
        (_w, (wide,)), = pl.escape_bands({"A"})
        self.assertTrue(b.overlaps(cap, wide, 0.0))          # any other part keeps the full clearance


class TestBgaGrid(unittest.TestCase):
    """Ball grid arrays are recognised from their pads: round SMD balls named A1.., on a grid."""
    def _fp(self, cols, rows, pitch, names=True, size=0.4):
        b = _import("board")

        class V:
            def __init__(self, x, y):
                self.x, self.y = x, y

        class Pad:
            def __init__(self, num, x, y):
                self.num, self.pos = num, V(int(x * 1e6), int(y * 1e6))

            def GetAttribute(self):
                return b.pcbnew.PAD_ATTRIB_SMD

            def GetNumber(self):
                return self.num

            def GetSize(self):
                return V(int(size * 1e6), int(size * 1e6))

            def GetPosition(self):
                return self.pos
        letters = "ABCDEFGHJKLMNPRTUVWY"
        pads = [Pad(f"{letters[j]}{i + 1}" if names else str(j * cols + i + 1), 100 + i * pitch, 100 + j * pitch)
                for j in range(rows) for i in range(cols)]
        return b, types.SimpleNamespace(Pads=lambda: pads)

    def test_tfbga(self):
        b, fp = self._fp(10, 10, 0.8)
        pitch, idx, cols, rows = b.bga_grid(fp)
        self.assertAlmostEqual(pitch, 0.8, places=6)
        self.assertEqual((cols, rows, len(idx)), (10, 10, 100))
        self.assertIn((9, 9), {ij for _p, ij in idx})

    def test_not_bga(self):
        b, fp = self._fp(10, 10, 1.27)                     # too coarse for a BGA
        self.assertIsNone(b.bga_grid(fp))
        b, fp = self._fp(10, 10, 0.8, names=False)         # numbered pads: a QFN/QFP, not balls
        self.assertIsNone(b.bga_grid(fp))
        b, fp = self._fp(3, 3, 0.8)                        # too few balls
        self.assertIsNone(b.bga_grid(fp))


class _V:
    """A stand-in for pcbnew.VECTOR2I (nanometres)."""
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __sub__(self, o):
        return _V(self.x - o.x, self.y - o.y)

    def EuclideanNorm(self):
        return (self.x ** 2 + self.y ** 2) ** 0.5


class TestTrackJoins(unittest.TestCase):
    """A track end joins another track as KiCad's DRC counts it: on its end point or its body,
    not merely inside its round end cap (track_dangling)."""

    def test_end_cap_is_not_a_joint(self):
        b = _import("board")
        mm = 1_000_000
        # a 0.35 mm track from (0, 0) to (2, 0) mm
        o = types.SimpleNamespace(GetStart=lambda: _V(0, 0), GetEnd=lambda: _V(2 * mm, 0),
                                  GetWidth=lambda: int(0.35 * mm))
        w = int(0.15 * mm)                                               # the stub's own width
        self.assertTrue(b._joins(o, _V(2 * mm, 0), w))                   # its end point
        self.assertTrue(b._joins(o, _V(1 * mm, int(0.1 * mm)), w))       # on its body: a T
        self.assertFalse(b._joins(o, _V(0, int(0.168 * mm)), w))         # in the wide cap only
        self.assertFalse(b._joins(o, _V(-int(0.1 * mm), 0), w))          # past the end, in the cap
        self.assertTrue(b._joins(o, _V(-int(0.055 * mm), 0), w))         # within half the narrower width

    def test_router_end_short_of_a_stub_end(self):
        b = _import("board")
        mm = 1_000_000
        # a 0.15 mm stub ending at x = 0; the router's 0.15 mm track ends 0.055 mm past it
        stub = types.SimpleNamespace(GetStart=lambda: _V(345_000, 0), GetEnd=lambda: _V(0, 0),
                                     GetWidth=lambda: int(0.15 * mm))
        self.assertTrue(b._joins(stub, _V(-55_000, 0), int(0.15 * mm)))


class TestBgaClearance(unittest.TestCase):
    def test_boxes_meet(self):
        rp = _import("repair")
        self.assertTrue(rp._meets((0, 0, 2, 2), (1, 1, 3, 3)))
        self.assertTrue(rp._meets((0, 0, 2, 2), (2, 0, 3, 1)))            # touching edges
        self.assertFalse(rp._meets((0, 0, 2, 2), (2.1, 0, 3, 1)))

    def test_cell_limit_inside_the_courtyard(self):
        rp = _import("repair")
        inner = ((0.0, 0.0, 10.0, 10.0), 0.2)
        self.assertEqual(rp.Grid._limit(0.25, inner, 5.0, 5.0), 0.2)     # under the BGA
        self.assertEqual(rp.Grid._limit(0.25, inner, 11.0, 5.0), 0.25)   # outside it
        self.assertEqual(rp.Grid._limit(0.25, None, 5.0, 5.0), 0.25)


if __name__ == "__main__":
    unittest.main()
