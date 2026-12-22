"""Unit tests for the footprint-parameter collector. Run: python -m unittest -v"""

import unittest

from data_pipeline.collect_footprint_params import (
    DimensionError,
    extract_urls,
    parse_dimension,
    resolve,
)


class ParseDimensionTest(unittest.TestCase):
    def test_number(self):
        self.assertEqual(parse_dimension(0.5), {"min": 0.5, "nom": 0.5, "max": 0.5})

    def test_symmetric_string(self):
        self.assertEqual(parse_dimension("1.5 +/- 0.2"), {"min": 1.3, "nom": 1.5, "max": 1.7})
        self.assertEqual(parse_dimension("1.5+/-0.2"), {"min": 1.3, "nom": 1.5, "max": 1.7})

    def test_asymmetric_string(self):
        self.assertEqual(parse_dimension("0.7 +0.1 -0.05"), {"min": 0.65, "nom": 0.7, "max": 0.8})
        self.assertEqual(parse_dimension("0.7-0.05+0.1"), {"min": 0.65, "nom": 0.7, "max": 0.8})

    def test_range_string(self):
        self.assertEqual(parse_dimension("0.2..0.3"), {"min": 0.2, "nom": 0.25, "max": 0.3})
        self.assertEqual(parse_dimension("0.2...0.22...0.3"), {"min": 0.2, "nom": 0.22, "max": 0.3})

    def test_dict_forms(self):
        self.assertEqual(parse_dimension({"nominal": 5.0, "tolerance": 0.1}),
                         {"min": 4.9, "nom": 5.0, "max": 5.1})
        self.assertEqual(parse_dimension({"minimum": 0.8, "maximum": 1.0}),
                         {"min": 0.8, "nom": 0.9, "max": 1.0})
        self.assertEqual(parse_dimension({"maximum": 3.5}), {"min": 3.5, "nom": 3.5, "max": 3.5})

    def test_list_tolerance_follows_generator_rules(self):
        # [negative, positive] / [positive, negative] / [both positive = -t0, +t1]
        self.assertEqual(parse_dimension({"nominal": 1.0, "tolerance": [-0.1, 0.2]}),
                         {"min": 0.9, "nom": 1.0, "max": 1.2})
        self.assertEqual(parse_dimension({"nominal": 1.0, "tolerance": [0.2, -0.1]}),
                         {"min": 0.9, "nom": 1.0, "max": 1.2})
        self.assertEqual(parse_dimension({"nominal": 1.0, "tolerance": [0.1, 0.2]}),
                         {"min": 0.9, "nom": 1.0, "max": 1.2})

    def test_rejects_inverted_range(self):
        with self.assertRaises(DimensionError):
            parse_dimension({"minimum": 0.6, "nominal": 0.55, "maximum": 0.5})

    def test_rejects_garbage(self):
        with self.assertRaises(DimensionError):
            parse_dimension("about one mm")
        with self.assertRaises(DimensionError):
            parse_dimension(True)


class ResolveTest(unittest.TestCase):
    def test_inherit_chain_and_defaults(self):
        doc = {
            "A": {"pitch": 0.5, "body_size_x": 3.0},
            "B": {"inherit": "A", "body_size_x": 4.0},
            "C": {"inherit": "B", "num_pins_x": 8},
        }
        merged = resolve("C", doc, {"library": "Package_DFN_QFN", "pitch": 1.0})
        self.assertEqual(merged, {"library": "Package_DFN_QFN", "pitch": 0.5,
                                  "body_size_x": 4.0, "num_pins_x": 8})

    def test_nested_override_keeps_parent_tolerance(self):
        doc = {
            "A": {"body_size_x": {"nominal": 1.3, "tolerance": 0.05}},
            "B": {"inherit": "A", "body_size_x": {"nominal": 1.4}},
        }
        merged = resolve("B", doc, {"ipc": {"class": "B", "density": "nominal"}})
        self.assertEqual(merged["body_size_x"], {"nominal": 1.4, "tolerance": 0.05})
        self.assertEqual(merged["ipc"], {"class": "B", "density": "nominal"})
        self.assertEqual(doc["A"]["body_size_x"], {"nominal": 1.3, "tolerance": 0.05})

    def test_cycle_detected(self):
        doc = {"A": {"inherit": "B"}, "B": {"inherit": "A"}}
        with self.assertRaises(ValueError):
            resolve("A", doc, {})


class ExtractUrlsTest(unittest.TestCase):
    def test_block_and_list(self):
        text = "see http://a.com/x.pdf, page 3\nand https://b.com/y.pdf)"
        self.assertEqual(extract_urls(text), ["http://a.com/x.pdf", "https://b.com/y.pdf"])
        self.assertEqual(extract_urls(["JEDEC MO-220", "https://c.com/z.pdf"]),
                         ["https://c.com/z.pdf"])
        self.assertEqual(extract_urls(None), [])


if __name__ == "__main__":
    unittest.main()
