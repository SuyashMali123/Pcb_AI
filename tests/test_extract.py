import unittest

from pcbai.dimextract import (
    Dim, adjust_refs, clean_text, count_fit, detect_body_and_pitch, extract_dimensions,
    parse_callouts, parse_table_rows,
)
from pcbai.pinextract import expand_numbers, extract_pin_table, parse_rows, plausible_name
from pcbai.packages import PackageError, family_for, split_pins, Template

TABLE_PAGE = """PACKAGE OUTLINE  VQFN-16 3x3
SYMBOL MIN NOM MAX
A 0.80 0.90 1.00
A1 0.00 0.02 0.05
A3 0.20 REF
b 0.18 0.25 0.30
D 2.90 3.00 3.10
E 2.90 3.00 3.10
D2 1.60 1.70 1.80
E2 1.60 1.70 1.80
e 0.50 BSC
L 0.30 0.40 0.50
"""

TI_DRAWING = """PACKAGE OUTLINE
22X 0.65
24X 0.30 0.19
TYP6.6 6.2
1.2 MAX
0.15
0.05
4.5
4.3
7.9
7.7
0.75
0.50
TSSOP - 1.2 mm max heightPW0024A
"""

QFN_REFS = {"pitch": 0.5, "body_size_x": 3.0, "body_size_y": 3.0, "overall_height": 0.9,
            "body_pcb_gap": 0.02, "lead_width": 0.25, "lead_len": 0.4, "lead_height": 0.2,
            "EP_size_x": 1.5, "EP_size_y": 1.5}
TSSOP_REFS = {"pitch": 0.65, "body_size_x": 4.4, "body_size_y": 7.8, "overall_size_x": 6.4,
              "overall_height": 1.2, "body_pcb_gap": 0.1, "lead_width": 0.245, "lead_len": 0.6,
              "lead_height": 0.145}


class DimTextTest(unittest.TestCase):
    def test_clean_drops_inches(self):
        self.assertNotIn(".0098", clean_text("0.25 (0.0098) ± stuff"))

    def test_table_rows(self):
        rows = {c.label: c.dim for c in parse_table_rows(TABLE_PAGE)}
        self.assertEqual(rows["A"].as_dict(), {"min": 0.8, "nom": 0.9, "max": 1.0})
        self.assertEqual(rows["e"].nom, 0.5)
        self.assertEqual(rows["E2"].nom, 1.7)

    def test_mm_and_inch_columns(self):
        rows = parse_table_rows("A 0.80 0.90 1.00 0.031 0.035 0.039")
        self.assertEqual(rows[0].dim.as_dict(), {"min": 0.8, "nom": 0.9, "max": 1.0})

    def test_callout_kinds(self):
        kinds = {c.kind: c.dim for c in parse_callouts("3.00 ±0.10\n0.17 – 0.27\n1.10 MAX\n0.50 BSC")}
        self.assertEqual(kinds["tol"].as_dict(), {"min": 2.9, "nom": 3.0, "max": 3.1})
        self.assertEqual(kinds["range"].as_dict(), {"min": 0.17, "max": 0.27})
        self.assertEqual(kinds["max"].max, 1.1)
        self.assertEqual(kinds["basic"].nom, 0.5)

    def test_stacked_triple_and_pair(self):
        c = parse_callouts("0.30\n0.25\n0.18\nx\n1.75\n1.35")
        triple = next(x for x in c if x.kind == "triple")
        self.assertEqual(triple.dim.as_dict(), {"min": 0.18, "nom": 0.25, "max": 0.3})
        pair = next(x for x in c if x.kind == "pair")
        self.assertEqual(pair.dim.as_dict(), {"min": 1.35, "max": 1.75})

    def test_count_prefix(self):
        c = parse_callouts("22X 0.65\n24X 0.30 0.19")
        self.assertEqual((c[0].count, c[0].dim.nom), (22, 0.65))
        self.assertEqual((c[1].count, c[1].dim.as_dict()), (24, {"min": 0.19, "max": 0.3}))
        self.assertLess(count_fit("pitch", 22, 24, False), 0)
        self.assertLess(count_fit("lead_width", 24, 24, False), 0)
        self.assertGreater(count_fit("pitch", 24, 24, False), 0.5)


class AssignTest(unittest.TestCase):
    def test_table_page_qfn(self):
        ex = extract_dimensions(TABLE_PAGE, QFN_REFS, "no_lead", quad=True, n_pins=16)
        d = {k: v.value for k, v in ex.dims.items()}
        self.assertEqual(d["EP_size_x"].nom, 1.7)
        self.assertEqual(d["lead_width"].nom, 0.25)
        self.assertEqual(d["overall_height"].max, 1.0)
        self.assertEqual(ex.dims["pitch"].source, "table")

    def test_ti_drawing_tssop(self):
        ex = extract_dimensions(TI_DRAWING, TSSOP_REFS, "gullwing", quad=False, n_pins=24)
        d = {k: v.value for k, v in ex.dims.items()}
        self.assertEqual(d["pitch"].nom, 0.65)
        self.assertEqual(d["lead_width"].as_dict(), {"min": 0.19, "max": 0.3})
        self.assertEqual((d["body_size_x"].min, d["body_size_x"].max), (4.3, 4.5))
        self.assertEqual((d["body_size_y"].min, d["body_size_y"].max), (7.7, 7.9))
        self.assertEqual(d["overall_size_x"].max, 6.6)
        self.assertEqual(d["overall_height"].max, 1.2)

    def test_hints_are_final(self):
        ex = extract_dimensions("6.2 TYP\n", {"body_size_x": 6.0, "body_size_y": 6.0}, "no_lead",
                                hints={"body_size_x": 6.0, "body_size_y": 6.0})
        self.assertEqual(ex.dims["body_size_x"].value.nom, 6.0)
        self.assertEqual(ex.dims["body_size_x"].source, "hint")

    def test_adjust_refs_scales_to_body(self):
        refs = {"body_size_x": 5.0, "body_size_y": 5.0, "EP_size_x": 3.4, "EP_size_y": 3.4, "lead_len": 0.4}
        adj = adjust_refs(refs, "no_lead", {"body_size_x": 6.0, "body_size_y": 6.0})
        self.assertAlmostEqual(adj["EP_size_x"], ((6 - 0.8 - 0.6) + 4.4) / 2)

    def test_detect_body_and_pitch(self):
        body, pitch, _ev = detect_body_and_pitch("16-pin QFN 3 mm x 3 mm body size\n0.50 BSC\npitch 0.5 mm")
        self.assertEqual(body, (3.0, 3.0))
        self.assertEqual(pitch, 0.5)


class PinTextTest(unittest.TestCase):
    def test_expand_numbers(self):
        self.assertEqual(expand_numbers("1, 2"), ["1", "2"])
        self.assertEqual(expand_numbers("4–7"), ["4", "5", "6", "7"])
        self.assertEqual(expand_numbers("A1"), ["A1"])

    def test_plausible_names(self):
        for good in ("VIN", "SS/TR", "PA0", "nRESET", "VDDIO"):
            self.assertTrue(plausible_name(good), good)
        for bad in ("Description", "THE", "12", "the"):
            self.assertFalse(plausible_name(bad), bad)

    def test_formats(self):
        text = "\n".join([
            "1, 2 SW O Switch node",                 # number first, list
            "VIN 3 5 P Input supply",                # name first, two package columns
            "4 6 EN I Enable",                       # two number columns first
            "FB (Pin 7): Feedback input",            # LTC style
            "P00(1) 8 1 I/O Port",                   # footnote marker
        ])
        rows = parse_rows(text, 1)
        names = {(r.name, r.column): r.numbers for r in rows}
        self.assertEqual(names[("SW", 0)], ["1", "2"])
        self.assertEqual(names[("VIN", 100)], ["3"])
        self.assertEqual(names[("VIN", 101)], ["5"])
        self.assertEqual(names[("EN", 0)], ["4"])
        self.assertEqual(names[("FB", 0)], ["7"])
        self.assertIn(("P00", 100), names)

    def test_table_choice_and_ep(self):
        page = "Pin Functions\nNAME NO. TYPE DESCRIPTION\n" + "\n".join([
            "SW 1 9 O Switch", "PGND 2 10 G Ground", "VIN 3 11 P Supply", "EN 4 12 I Enable",
            "FB 5 1 I Feedback", "AGND 6 2 G Analog ground", "PG 7 3 OD Power good", "VOS 8 4 I Sense",
        ]) + "\nExposed thermal pad. Connect to GND."
        t = extract_pin_table(["intro", page], expected_pins=8, has_ep=True)
        got = {p.number: (p.name, p.type) for p in t.pins}
        self.assertEqual(got["1"], ("SW", "output"))
        self.assertEqual(got["7"], ("PG", "open_collector"))
        self.assertEqual(got["9"][0], "GND")
        self.assertEqual(len(t.pins), 9)


class PackageTest(unittest.TestCase):
    def test_family_for(self):
        self.assertEqual(family_for("TSSOP"), ("gullwing", False))
        self.assertEqual(family_for("LQFP"), ("gullwing", True))
        self.assertEqual(family_for("WSON"), ("no_lead", False))
        self.assertEqual(family_for("VQFN"), ("no_lead", True))
        with self.assertRaises(PackageError):
            family_for("TO-220")

    def test_split_pins(self):
        dual = Template({"name": "t", "family": "gullwing", "num_pins_x": 0, "num_pins_y": 7}, 0)
        self.assertEqual(split_pins(dual, 24, None, False), (0, 12))
        quad = Template({"name": "q", "family": "no_lead", "num_pins_x": 4, "num_pins_y": 4}, 0)
        self.assertEqual(split_pins(quad, 16, (3, 3), True), (4, 4))
        self.assertEqual(split_pins(quad, 28, (4, 5), True), (6, 8))
        with self.assertRaises(PackageError):
            split_pins(dual, 7, None, False)


if __name__ == "__main__":
    unittest.main()
