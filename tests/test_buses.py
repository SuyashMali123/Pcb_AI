"""CAN and RS-485: recipes, inherited library symbols, pair planning, pair geometry."""
import tempfile
import unittest
from pathlib import Path

from pcbai.kicadlib import symbol_dir

HAVE_LIBS = symbol_dir() is not None

BUS_SPEC = {
    "name": "bus_node",
    "board": {"layers": 4, "size_mm": [60, 45], "mounting_holes": {"count": 4, "diameter_mm": 3.2, "inset_mm": 3.5}},
    "fab": "jlcpcb_4layer",
    "power": {"input": "USB-C 5 V, sink only", "rails": [{"name": "+3V3", "voltage": 3.3, "current_a": 0.5}]},
    "parts": [
        {"ref": "U1", "mpn": "STM32G0B1CBT6", "role": "MCU"},
        {"ref": "U2", "mpn": "TPS62130", "role": "3.3 V buck"},
        {"ref": "J1", "mpn": "USB4105-GF-A", "role": "USB-C receptacle"},
        {"ref": "U3", "mpn": "SN65HVD230", "role": "CAN transceiver"},
        {"ref": "U4", "mpn": "MAX3485", "role": "RS-485 transceiver"},
    ],
    "interfaces": [{"type": "USB2"}, {"type": "CAN", "edge": "bottom"}, {"type": "RS-485", "edge": "right"}],
    "constraints": {"passive_size": "0402", "connectors_on_edge": ["J1"]},
}


@unittest.skipUnless(HAVE_LIBS, "KiCad libraries not installed")
class TestBusDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pcbai.design import build_circuit
        cls.d = build_circuit(BUS_SPEC)

    def test_can(self):
        c = self.d.circ
        self.assertIn(("U3", "7"), c.nets["CAN_H"])
        self.assertIn(("U3", "6"), c.nets["CAN_L"])
        self.assertIn(("U3", "8"), c.nets["GND"])                       # Rs: high-speed mode
        alts = set(c.parts["U1"].alternates.values())
        self.assertTrue(any(a.startswith("FDCAN") and "TX" in a for a in alts), alts)
        split = [r for r, p in c.parts.items() if p.value == "60.4"]
        self.assertEqual(len(split), 2)                                  # split termination
        esd = [r for r, p in c.parts.items() if p.value == "NUP2105L"]
        self.assertEqual(len(esd), 2)                                    # one per bus

    def test_rs485(self):
        c = self.d.circ
        self.assertIn(("U4", "6"), c.nets["RS485_A"])
        self.assertIn(("U4", "2"), c.nets["RS485_DE"])                   # /RE and DE together
        self.assertIn(("U4", "3"), c.nets["RS485_DE"])
        alts = set(c.parts["U1"].alternates.values())
        self.assertTrue(any("_DE" in a for a in alts), alts)            # hardware driver enable
        self.assertTrue(any(p.value == "120" for p in c.parts.values()))
        self.assertEqual(sorted(self.d.edge_parts.values()), ["bottom", "right"])

    def test_pairs_planned(self):
        from pcbai.pcb import make_plan
        plan = make_plan(self.d, Path(tempfile.mkdtemp()), "t")
        kinds = {p["kind"]: p for p in plan["diff_pairs"]}
        self.assertEqual(set(kinds), {"USB", "CAN", "RS485"})
        self.assertTrue(kinds["CAN"]["controlled"])
        self.assertAlmostEqual(kinds["CAN"]["z"], 120, delta=6)
        self.assertAlmostEqual(kinds["USB"]["z"], 90, delta=5)
        self.assertEqual(plan["edge_side"][next(r for r, s in self.d.edge_parts.items() if s == "bottom")], "bottom")


@unittest.skipUnless(HAVE_LIBS, "KiCad libraries not installed")
class TestInheritedSymbols(unittest.TestCase):
    def test_extends(self):
        from pcbai.schematic import SymbolLibrary
        lib = SymbolLibrary()
        # MAX3485 extends LTC2850xS8 and leaves Footprint empty: KiCad keeps the base's
        self.assertEqual(lib.get("Interface_UART:MAX3485").props["Footprint"], "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm")
        # THVD1450D extends MAX481E, which extends another symbol: two levels
        self.assertEqual(len({p.number for p in lib.get("Interface_UART:THVD1450D").pins}), 8)


class TestPairGeometry(unittest.TestCase):
    def test_widen_chamfers(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pcbai" / "kicad_side"))
        from diffpair import _clean, _offset, _widen_chamfers
        path = [(0, 0), (5, 0), (5, 3), (5.0, 4.9), (4.9, 5.0), (2, 5)]     # 0.14 mm chamfer at a 90 corner
        off = 0.245
        self.assertNotEqual(len(_clean(_offset(path, off))), len(_clean(_offset(path, -off))))
        wide = _widen_chamfers(path, 2 * off * 0.4142 + 0.12)
        self.assertEqual(len(_clean(_offset(wide, off))), len(_clean(_offset(wide, -off))))
        for a, b in zip(wide, wide[1:]):                                 # still 0/45/90 degrees
            dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
            self.assertTrue(dx < 1e-9 or dy < 1e-9 or abs(dx - dy) < 1e-9, (a, b))

    def test_request_buses(self):
        from pcbai.request import parse_request
        r = parse_request("4 layer 60x45 mm board, USB-C power, STM32G0B1CBT6, CAN bus and RS-485, SWD")
        roles = {p["role"]: p["mpn"] for p in r.spec["parts"]}
        self.assertEqual(roles["CAN transceiver"], "SN65HVD230")
        self.assertEqual(roles["RS-485 transceiver"], "MAX3485")
        self.assertIn("3.3 V buck", roles)          # transceiver load makes an LDO too hot
        self.assertEqual({i["type"] for i in r.spec["interfaces"]} >= {"CAN", "RS485"}, True)


class TestStripline(unittest.TestCase):
    def test_impedance(self):
        from pcbai.pcb import stripline_diff, stripline_z0
        # centred 0.1 mm trace between planes 0.2 mm away, er 4.3: ~57 ohm single, ~103 ohm pair
        self.assertAlmostEqual(stripline_z0(0.1, 0.2, 0.2, 4.3), 57.1, delta=0.5)
        self.assertAlmostEqual(stripline_diff(0.1, 0.2, 0.2, 0.2, 4.3), 102.9, delta=0.5)
        # off-centre: closer to one plane lowers the impedance
        self.assertLess(stripline_z0(0.1, 0.15, 0.4, 4.3), stripline_z0(0.1, 0.275, 0.275, 4.3))

    def test_layers_and_rules(self):
        from pcbai.pcb import layer_heights, pair_on_layer, pair_rules, set_routing_layers
        h = layer_heights(6, {})
        self.assertEqual(set(h), {"F.Cu", "In2.Cu", "B.Cu"})
        self.assertEqual(h["In2.Cu"][0], "stripline")
        self.assertAlmostEqual(h["In2.Cu"][1], 0.3)                    # In1 (GND) to In2
        self.assertAlmostEqual(h["In2.Cu"][2], 0.4)                    # In2 to In3 (PWR)
        g = pair_on_layer(90, h["In2.Cu"], 0.2, 0.1)
        self.assertEqual(g["model"], "stripline")
        self.assertAlmostEqual(g["z"], 90, delta=3)
        self.assertLess(g["w"], pair_on_layer(90, h["F.Cu"], 0.2, 0.1)["w"])   # narrower inside
        rules = pair_rules([{"kind": "USB", "z_target": 90.0, "layers": {"In2.Cu": g}}])
        self.assertIn('(layer "In2.Cu")', rules)
        self.assertIn("A.NetClass == 'USB'", rules)
        with tempfile.TemporaryDirectory() as tmp:
            dsn = Path(tmp) / "t.dsn"
            dsn.write_text("(class USB /USB_D+ /USB_D-\n      (circuit\n        (use_via x)\n      )\n)")
            set_routing_layers(dsn, [])
            self.assertIn("(use_layer F.Cu B.Cu)", dsn.read_text())


@unittest.skipUnless(HAVE_LIBS, "KiCad libraries not installed")
class TestScarcePins(unittest.TestCase):
    def test_usb_pins_kept_free(self):
        """STM32G474: USART1's DE and FDCAN1 can sit on PA11/PA12, the only USB pins: the
        transceivers take other instances or pins, so USB still fits."""
        from pcbai.design import build_circuit
        spec = dict(BUS_SPEC, parts=[dict(p, mpn="STM32G474VEH6") if p["ref"] == "U1" else p
                                     for p in BUS_SPEC["parts"]])
        d = build_circuit(spec)
        alts = set(d.circ.parts["U1"].alternates.values())
        self.assertTrue({"USB_DP", "USB_DM"} <= alts, alts)
        self.assertTrue(any(a.startswith("FDCAN") for a in alts))
        self.assertTrue(any(a.endswith("_DE") for a in alts))


if __name__ == "__main__":
    unittest.main()
