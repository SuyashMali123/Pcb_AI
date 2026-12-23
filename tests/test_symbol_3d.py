import tempfile
import unittest
from pathlib import Path

from pcbai.footprint import missing_3d_params, relink_model
from pcbai.model3d import courtyard_extent
from pcbai.sexpr import Sym, dumps, find, find_all, loads, walk
from pcbai.symbol import (
    GRID, Pin, SymbolError, SymbolSpec, check_symbol_footprint, check_symbol_node, make_symbol,
    normalize_type, pins_from_rows, write_library,
)


def buck_pins():
    return pins_from_rows([
        {"pin": "1, 2, 3", "name": "SW", "type": "O"},
        {"pin": "4", "name": "PG", "type": "OD"},
        {"pin": "5", "name": "FB", "type": "I"},
        {"pin": "6", "name": "AGND", "type": "G"},
        {"pin": "10", "name": "AVIN", "type": "P"},
        {"pin": "11", "name": "PVIN", "type": "P"},
        {"pin": "12", "name": "PVIN", "type": "P"},
        {"pin": "13", "name": "EN", "type": "I"},
        {"pin": "15", "name": "PGND", "type": "G"},
        {"pin": "17", "name": "PGND", "type": ""},
    ])


class SexprTest(unittest.TestCase):
    def test_roundtrip(self):
        node = [Sym("a"), "quoted \"text\"\\", 1, -2.5, [Sym("b"), Sym("yes")], [Sym("c"), [Sym("d"), 0.1]]]
        back = loads(dumps(node))
        self.assertEqual(back, node)
        self.assertIsInstance(back[4][1], Sym)

    def test_number_format(self):
        self.assertIn("(at 0 -2.54 90)", dumps([Sym("at"), 0.0, -2.54, 90]))
        self.assertIn("1.27", dumps([Sym("x"), 1.2700000001]))

    def test_unbalanced(self):
        with self.assertRaises(ValueError):
            loads("(a (b)")


class PinTableTest(unittest.TestCase):
    def test_aliases_and_inference(self):
        self.assertEqual(normalize_type("I/O", "PA0"), ("bidirectional", False))
        self.assertEqual(normalize_type("open drain", "PG"), ("open_collector", False))
        self.assertEqual(normalize_type("", "GND"), ("power_in", True))
        self.assertEqual(normalize_type("", "VDDIO"), ("power_in", True))
        self.assertEqual(normalize_type("", "NC"), ("no_connect", True))
        self.assertEqual(normalize_type("", "PB12"), ("bidirectional", True))
        self.assertEqual(normalize_type(None, "VOUT"), ("power_out", True))
        with self.assertRaises(SymbolError):
            normalize_type("banana", "X")

    def test_multi_number_rows(self):
        pins = buck_pins()
        self.assertEqual([p.number for p in pins if p.name == "SW"], ["1", "2", "3"])

    def test_duplicate_number_rejected(self):
        pins = [Pin("1", "A", "input"), Pin("1", "B", "input")]
        with self.assertRaises(SymbolError):
            make_symbol(SymbolSpec("X", pins))


class LayoutTest(unittest.TestCase):
    def setUp(self):
        self.node, self.layout, self.warnings = make_symbol(SymbolSpec("BUCK", buck_pins(), footprint="L:F"))
        self.by_num = {p.pin.number: p for p in self.layout.pins}

    def test_checks_pass_and_on_grid(self):
        self.assertEqual(check_symbol_node(self.node), [])
        for p in self.layout.pins:
            self.assertAlmostEqual(p.x / GRID, round(p.x / GRID))
            self.assertAlmostEqual(p.y / GRID, round(p.y / GRID))

    def test_sides(self):
        self.assertEqual(self.by_num["5"].rot, 0)      # input left
        self.assertEqual(self.by_num["1"].rot, 180)    # output right
        self.assertEqual(self.by_num["10"].rot, 270)   # supply top
        self.assertEqual(self.by_num["6"].rot, 90)     # ground bottom

    def test_stacking(self):
        sw = [self.by_num[n] for n in ("1", "2", "3")]
        self.assertEqual({(p.x, p.y) for p in sw}, {(sw[0].x, sw[0].y)})
        self.assertEqual([p.hidden for p in sw], [False, True, True])
        self.assertEqual([p.type for p in sw], ["output", "passive", "passive"])

    def test_inferred_type_warned(self):
        self.assertTrue(any("pin 17" in w for w in self.warnings))

    def test_nc_pins_not_stacked(self):
        pins = [Pin("1", "IN", "input"), Pin("2", "NC", "no_connect"), Pin("3", "NC", "no_connect")]
        _n, lay, _w = make_symbol(SymbolSpec("X", pins))
        nc = [p for p in lay.pins if p.pin.name == "NC"]
        self.assertNotEqual((nc[0].x, nc[0].y), (nc[1].x, nc[1].y))
        self.assertFalse(any(p.hidden for p in nc))

    def test_bad_symbol_name(self):
        with self.assertRaises(SymbolError):
            make_symbol(SymbolSpec("A:B", buck_pins()))

    def test_library_write_and_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "x.kicad_sym"
            write_library(lib, [self.node])
            write_library(lib, [self.node])  # same name: replaced, not duplicated
            other, _l, _w = make_symbol(SymbolSpec("OTHER", buck_pins()))
            write_library(lib, [other])
            parsed = loads(lib.read_text())
            self.assertEqual(find(parsed, "version")[1], 20241209)
            self.assertEqual([s[1] for s in find_all(parsed, "symbol")], ["BUCK", "OTHER"])
            props = {p[1]: p[2] for p in walk(find_all(parsed, "symbol")[0], "property")}
            self.assertEqual(props["Footprint"], "L:F")


class FootprintCrossCheckTest(unittest.TestCase):
    MOD = '''(footprint "F"
	(pad "1" smd roundrect (at 0 0) (size 1 1) (layers "F.Cu"))
	(pad "2" smd roundrect (at 1 0) (size 1 1) (layers "F.Cu"))
	(pad "3" smd rect (at 0 0) (size 1 1) (layers "F.Cu"))
	(pad "3" thru_hole circle (at 0 0) (size 0.5 0.5) (layers "*.Cu"))
	(pad "" np_thru_hole circle (at 2 2) (size 1 1) (layers "*.Cu"))
	(fp_line (start -2 -1.5) (end 2 -1.5) (stroke (width 0.05) (type solid)) (layer "F.CrtYd"))
	(fp_line (start -2 1.5) (end 2 1.5) (stroke (width 0.05) (type solid)) (layer "F.CrtYd"))
	(fp_line (start -1 -3) (end 1 -3) (stroke (width 0.05) (type solid)) (layer "F.SilkS"))
	(model "${KICAD9_3DMODEL_DIR}/Lib.3dshapes/F.step" (offset (xyz 0 0 0)))
)
'''

    def test_pins_vs_pads(self):
        with tempfile.TemporaryDirectory() as tmp:
            mod = Path(tmp) / "F.kicad_mod"
            mod.write_text(self.MOD)
            ok = [Pin("1", "A"), Pin("2", "B"), Pin("3", "EP")]
            self.assertEqual(check_symbol_footprint(ok, mod), [])
            bad = [Pin("1", "A"), Pin("4", "C")]
            probs = check_symbol_footprint(bad, mod)
            self.assertTrue(any("no footprint pad: 4" in p for p in probs))
            self.assertTrue(any("no symbol pin: 2, 3" in p for p in probs))

    def test_courtyard_ignores_other_layers(self):
        with tempfile.TemporaryDirectory() as tmp:
            mod = Path(tmp) / "F.kicad_mod"
            mod.write_text(self.MOD)
            self.assertEqual(courtyard_extent(mod), (-2.0, -1.5, 2.0, 1.5))

    def test_relink_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            mod = Path(tmp) / "F.kicad_mod"
            mod.write_text(self.MOD)
            relink_model(mod, "${KIPRJMOD}/lib/", "Lib", "F")
            self.assertIn('(model "${KIPRJMOD}/lib/Lib.3dshapes/F.step"', mod.read_text())


class Missing3dTest(unittest.TestCase):
    def test_requirements(self):
        self.assertEqual(missing_3d_params("no_lead", {"overall_height": 0.9}), [])
        self.assertEqual(missing_3d_params("no_lead", {}), ["overall_height"])
        self.assertEqual(missing_3d_params("gullwing", {"body_height": 1, "body_pcb_gap": 0.1, "lead_height": 0.2}), [])
        self.assertEqual(len(missing_3d_params("gullwing", {"body_height": 1})), 2)
        self.assertTrue(missing_3d_params("PLCC", {}))
        bga = {"body_height": 1, "overall_height": 1.2}
        self.assertEqual(missing_3d_params("grid_array", bga), ["ball_diameter"])
        self.assertEqual(missing_3d_params("grid_array", {**bga, "ball_diameter": 0.3}), [])


if __name__ == "__main__":
    unittest.main()
