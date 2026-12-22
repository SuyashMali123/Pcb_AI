"""Unit tests for pcbai helpers (no generator or KiCad needed). Run: python -m unittest -v"""

import unittest

from pcbai.footprint import FootprintError, build_spec, dims_to_generator, glob_escape, restore_int_keys
from pcbai.pagefind import PackageHint, score_page
from pcbai.sources import parse_sources


class ParseSourcesTest(unittest.TestCase):
    def test_dict_with_page(self):
        refs, text = parse_sources({"url": "https://st.com/ds.pdf", "page": 87})
        self.assertEqual(refs, [{"url": "https://st.com/ds.pdf", "page": 87}])
        self.assertEqual(text, "https://st.com/ds.pdf#page=87")

    def test_string_with_fragment_and_standard(self):
        refs, text = parse_sources("JEDEC MO-220, https://ti.com/a.pdf#page=14, https://x.org/b.pdf")
        self.assertEqual(refs, [{"url": "https://ti.com/a.pdf", "page": 14},
                                {"url": "https://x.org/b.pdf", "page": None}])
        self.assertIn("JEDEC MO-220", text)

    def test_list_mixed(self):
        refs, _ = parse_sources([{"url": "https://ti.com/ds.pdf", "page": 42},
                                 {"url": "https://ti.com/pkg.pdf"}])
        self.assertEqual([r["page"] for r in refs], [42, None])

    def test_page_only_applies_to_first_url(self):
        refs, _ = parse_sources({"url": "https://a.com/1.pdf, https://b.com/2.pdf", "page": 5})
        self.assertEqual([r["page"] for r in refs], [5, None])

    def test_empty(self):
        self.assertEqual(parse_sources(None), ([], ""))


class FootprintHelpersTest(unittest.TestCase):
    def test_restore_int_keys(self):
        self.assertEqual(restore_int_keys({"pad_overrides": {"1": {"move": [0.1, None]}}, "x": [{"2": 3}]}),
                         {"pad_overrides": {1: {"move": [0.1, None]}}, "x": [{2: 3}]})

    def test_glob_escape(self):
        self.assertEqual(glob_escape("BGA[1]*"), "BGA[[]1[]][*]")

    def test_dims_to_generator(self):
        self.assertEqual(dims_to_generator({"pitch": {"min": 0.5, "nom": 0.5, "max": 0.5},
                                            "body_size_x": {"min": 4.9, "nom": 5.0, "max": 5.1}}),
                         {"pitch": 0.5, "body_size_x": {"minimum": 4.9, "nominal": 5.0, "maximum": 5.1}})

    def test_build_spec_requires_source_and_sizes(self):
        with self.assertRaises(FootprintError):
            build_spec({"body_size_x": 5, "body_size_y": 5, "pitch": 0.5})
        with self.assertRaises(FootprintError):
            build_spec({"body_size_x": 5, "pitch": 0.5}, datasheet="https://a.com/x.pdf")
        spec = build_spec({"body_size_x": 5, "body_size_y": 5, "pitch_x": 0.8, "pitch_y": 0.65},
                          datasheet={"url": "https://a.com/x.pdf", "page": 3})
        self.assertEqual(spec["size_source"], "https://a.com/x.pdf#page=3")


class PageScoreTest(unittest.TestCase):
    OUTLINE = ("package outline qfn32 5x5 mm seating plane bottom view dimensions in mm "
               "symbol min nom max a 0.80 0.90 1.00 b 0.18 0.25 0.30 d 4.90 5.00 5.10 e 0.50 bsc")
    ELECTRICAL = "electrical characteristics absolute maximum ratings supply voltage 3.3 v typical"
    OTHER_PKG = ("package outline tssop20 seating plane dimensions in mm min nom max "
                 "a 1.20 b 0.19 0.30 d 6.40 6.50 6.60")

    def test_outline_beats_electrical(self):
        hint = PackageHint("QFN", 32, 5.0, 5.0, 0.5)
        outline = score_page(self.OUTLINE, 9, 10, hint)
        electrical = score_page(self.ELECTRICAL, 9, 10, hint)
        self.assertGreater(outline.score, electrical.score + 10)
        self.assertIn("QFN 32 pins", outline.reasons)

    def test_other_package_is_penalised(self):
        hint = PackageHint("QFN", 32, 5.0, 5.0, 0.5)
        self.assertGreater(score_page(self.OUTLINE, 5, 10, hint).score,
                           score_page(self.OTHER_PKG, 5, 10, hint).score)

    def test_empty_page(self):
        self.assertLess(score_page("   ", 0, 1, PackageHint()).score, 0)


if __name__ == "__main__":
    unittest.main()
