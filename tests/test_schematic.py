import tempfile
import unittest
from pathlib import Path

from pcbai.design import build_circuit, e96, fmt, load_spec, parse_value
from pcbai.kicad import kicad_cli_command
from pcbai.kicadlib import _name_matches, symbol_dir
from pcbai.schematic import (
    Circuit, SchematicError, SymbolLibrary, compare_netlists, export_netlist, run_erc, to_kicad9,
    write_schematic,
)
from pcbai.sexpr import Sym, dumps, loads

HAVE_LIBS = symbol_dir() is not None
HAVE_CLI = kicad_cli_command() is not None
EXAMPLE = Path(__file__).resolve().parents[1] / "designs" / "example" / "spec.yaml"


class ValueTest(unittest.TestCase):
    def test_e96(self):
        self.assertAlmostEqual(e96(312.5e3), 316e3)
        self.assertAlmostEqual(e96(5.1e3), 5.11e3)
        self.assertAlmostEqual(e96(99e3), 100e3)

    def test_fmt_and_parse(self):
        self.assertEqual(fmt(4.7e-6, "C"), "4.7u")
        self.assertEqual(fmt(100e-9, "C"), "100n")
        self.assertEqual(fmt(316e3, "R"), "316k")
        self.assertEqual(fmt(1e6, "R"), "1M")
        self.assertEqual(fmt(2.2e-6, "H"), "2.2uH")
        self.assertEqual(fmt(47, "R"), "47")
        self.assertAlmostEqual(parse_value("4.7k"), 4700)
        self.assertAlmostEqual(parse_value("100nF"), 100e-9)

    def test_part_number_matching(self):
        self.assertEqual(_name_matches("TPS62130", "TPS62130"), 100)
        self.assertGreaterEqual(_name_matches("STM32G0B1CBTx", "STM32G0B1CBT6"), 90)
        self.assertGreater(_name_matches("SHT4x", "SHT40-AD1B"), 0)
        self.assertEqual(_name_matches("SHT3x", "SHT40-AD1B"), 0)
        self.assertEqual(_name_matches("LM317", "TPS62130"), 0)


class Kicad9Test(unittest.TestCase):
    def test_to_kicad9(self):
        node = loads('(symbol "x" (power global) (in_pos_files yes) (property "Reference" "#PWR" '
                     '(at 0 0 0) (show_name no) (hide yes) (effects (font (size 1.27 1.27)))))')
        out = dumps(to_kicad9(node))
        self.assertNotIn("in_pos_files", out)
        self.assertNotIn("show_name", out)
        self.assertNotIn("global", out)
        self.assertIn("(power)", out)
        self.assertRegex(out, r"\(effects[\s\S]*\(hide yes\)")


@unittest.skipUnless(HAVE_LIBS, "KiCad symbol libraries not installed")
class CircuitTest(unittest.TestCase):
    def setUp(self):
        self.c = Circuit("t")
        self.c._lib = SymbolLibrary()

    def test_connect_by_name_and_conflicts(self):
        u = self.c.add("U", "Regulator_Switching:TPS62130", "TPS62130")
        self.c.connect("VIN", (u, "VIN"))
        self.assertEqual(self.c.nets["VIN"], {(u, "10"), (u, "11"), (u, "12")})
        with self.assertRaises(SchematicError):
            self.c.connect("OTHER", (u, "10"))
        with self.assertRaises(SchematicError):
            self.c.connect("X", (u, "NOPE"))

    def test_unconnected_pins_block_writing(self):
        r = self.c.add("R", "Device:R", "10k")
        self.c.connect("A", (r, "1"))
        self.assertEqual([x[1] for x in self.c.unconnected()], ["2"])
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(SchematicError):
            write_schematic(self.c, Path(tmp) / "t.kicad_sch")


@unittest.skipUnless(HAVE_LIBS, "KiCad symbol libraries not installed")
class DesignTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = build_circuit(load_spec(EXAMPLE))

    def test_support_circuits(self):
        c = self.d.circ
        values = {(p.lib_id, p.value) for p in c.parts.values()}
        self.assertIn(("Device:R", "316k"), values)        # TPS62130 feedback for 3.3 V
        self.assertIn(("Device:R", "5.1k"), values)        # USB-C Rd
        self.assertIn(("Device:R", "4.7k"), values)        # I2C pull-ups from the spec
        cc = [r for r, p in c.parts.items() if p.value == "5.1k"]
        self.assertEqual(len(cc), 2)
        self.assertEqual(len([p for p in c.parts.values() if p.lib_id == "Mechanical:MountingHole"]), 4)

    def test_mcu_pins_from_alternates(self):
        c = self.d.circ
        alts = c.parts["U1"].alternates
        self.assertEqual(set(alts.values()) >= {"USB_DM (PA11)", "USB_DP (PA12)", "SYS_SWDIO", "SYS_SWCLK"}, True)
        scl = next(p for p, a in alts.items() if a.startswith("I2C") and a.endswith("SCL"))
        self.assertIn(("U1", scl), c.nets["I2C_SCL"])
        self.assertIn(("U3", "2"), c.nets["I2C_SCL"])     # SHT4x SCL
        self.assertEqual(c.unconnected(), [])

    def test_passive_sizes(self):
        fps = {p.value: p.footprint for p in self.d.circ.parts.values() if p.lib_id == "Device:C"}
        self.assertIn("0402", fps["100n"])
        self.assertIn("0805", fps["22u"])

    @unittest.skipUnless(HAVE_CLI, "kicad-cli not installed")
    def test_erc_and_netlist(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "build") as tmp:
            sch = write_schematic(self.d.circ, Path(tmp) / "t.kicad_sch")
            violations, _ = run_erc(sch)
            self.assertEqual([v["description"] for v in violations], [])
            self.assertEqual(compare_netlists(self.d.circ, export_netlist(sch)), [])


if __name__ == "__main__":
    unittest.main()
