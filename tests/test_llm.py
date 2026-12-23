import json
import random
import unittest
from pathlib import Path

from data_pipeline.build_training_set import (ground_dims, ground_pins, kicad_pin_name, page_numbers, split_of,
                                              synth_dims, synth_pins)
from pcbai.llm import (dims_answer, dims_messages, new_report, parse_dims, parse_pins, pins_answer, prepare_text,
                       score, summary)
from pcbai.part import merge_model_dims
from pcbai.dimextract import Dim, Extracted

FP = Path("data/processed/footprint_params.jsonl")
SYM = Path("data/processed/symbol_pins.jsonl")


class TestParse(unittest.TestCase):
    def test_dims_roundtrip_and_inch(self):
        a = dims_answer("inch", {"pitch": [None, 0.05, None], "body_size_x": [0.15, 0.154, 0.157]})
        d = parse_dims(a)
        self.assertAlmostEqual(d["pitch"]["nom"], 1.27, places=3)
        self.assertAlmostEqual(d["body_size_x"]["max"], 3.9878, places=3)
        self.assertIsNone(d["pitch"]["min"])

    def test_dims_tolerates_chatter_and_drops_junk(self):
        d = parse_dims('Sure:\n```json\n{"units":"mm","pitch":[null,0.5,null],"bogus":[1,2,3],'
                       '"lead_width":[0.2,"x",0.3],"body_size_x":[null,null,null]}\n```')
        self.assertEqual(list(d), ["pitch"])

    def test_pins(self):
        self.assertEqual(parse_pins(pins_answer([("1", "VDD"), ("2", "GND"), ("1", "dup")])),
                         [("1", "VDD"), ("2", "GND")])
        with self.assertRaises(ValueError):
            parse_pins("no json here")

    def test_prepare_text_window(self):
        noise = "\n".join(f"Ordering information line {i} lorem ipsum" for i in range(300))
        table = "\n".join(["DIM MIN NOM MAX", "A - - 1.20", "A1 0.05 0.10 0.15", "b 0.19 0.25 0.30",
                           "D 4.90 5.00 5.10", "E 6.20 6.40 6.60", "E1 4.30 4.40 4.50", "e 0.65 BSC"])
        out = prepare_text(noise + "\n" + table + "\n" + noise, "dims", max_chars=1500)
        self.assertLessEqual(len(out), 1500)
        self.assertIn("E1 4.30 4.40 4.50", out)

    def test_messages_carry_hint_and_keys(self):
        m = dims_messages("e 0.65 BSC", "TSSOP", 14, ["pitch", "body_size_x"])
        self.assertIn("TSSOP, 14 pins", m[1]["content"])
        self.assertIn("pitch, body_size_x", m[1]["content"])

    def test_score(self):
        r = new_report()
        ref = dims_answer("mm", {"pitch": [None, 0.65, None], "body_size_x": [4.3, 4.4, 4.5]})
        self.assertTrue(score(r, "dims", dims_answer("mm", {"pitch": [None, 0.65, None], "body_size_x": [None, 4.9, None]}), ref))
        self.assertFalse(score(r, "dims", "garbage", ref))
        self.assertEqual((r["dims"]["keys"], r["dims"]["keys_right"]), (4, 1))
        score(r, "pins", pins_answer([("1", "vdd"), ("2", "GND")]), pins_answer([("1", "VDD"), ("2", "GND")]))
        self.assertEqual(summary(r)["pins_tables_exact"], "1/1")


class TestMerge(unittest.TestCase):
    def test_merge_rules(self):
        ex = {"pitch": Extracted(Dim(None, 0.65, None), "table", "e 0.65 BSC", 0.8),
              "body_size_x": Extracted(Dim(None, 4.4, None), "template", "tpl", 0.3),
              "lead_width": Extracted(Dim(0.19, None, 0.30), "drawing", "0.19-0.30", 0.7)}
        model = {"pitch": {"min": None, "nom": 0.65, "max": None}, "body_size_x": {"min": 4.3, "nom": 4.4, "max": 4.5},
                 "lead_width": {"min": None, "nom": 0.5, "max": None}, "lead_len": {"min": 0.45, "nom": 0.6, "max": 0.75}}
        notes = merge_model_dims(ex, model, ["pitch", "body_size_x", "lead_width", "lead_len"], given=set())
        self.assertEqual(ex["pitch"].confidence, 0.9)                 # agreement
        self.assertEqual(ex["body_size_x"].confidence, 0.9)            # agrees with the template value
        self.assertEqual(ex["lead_width"].source, "drawing")          # confident rule value kept ...
        self.assertTrue(any("lead_width" in n for n in notes))        # ... and the disagreement noted
        self.assertEqual(ex["lead_len"].source, "model")              # filled in by the model

    def test_insane_model_values_ignored(self):
        ex = {"pitch": Extracted(Dim(None, 0.65, None), "table", "e", 0.8),
              "body_size_x": Extracted(Dim(None, 4.4, None), "table", "E1", 0.8)}
        model = {"lead_len": {"min": 0.65, "nom": 0.3, "max": 0.19},          # min > max
                 "overall_size_x": {"min": None, "nom": 12.0, "max": None},  # body 4.4: impossible
                 "lead_width": {"min": None, "nom": 0.25, "max": None}}
        notes = merge_model_dims(ex, model, ["lead_len", "overall_size_x", "lead_width"], set(), "gullwing")
        self.assertNotIn("lead_len", ex)
        self.assertNotIn("overall_size_x", ex)
        self.assertEqual(ex["lead_width"].source, "model")
        self.assertEqual(sum("sanity" in n for n in notes), 2)

    def test_given_values_untouched(self):
        ex = {}
        merge_model_dims(ex, {"pitch": {"min": None, "nom": 0.5, "max": None}}, ["pitch"], given={"pitch"})
        self.assertEqual(ex, {})


class TestDatasetHelpers(unittest.TestCase):
    def test_pin_names(self):
        self.assertEqual(kicad_pin_name("~{RESET}"), "RESET")
        self.assertEqual(kicad_pin_name("V_{DD}"), "VDD")
        self.assertEqual(kicad_pin_name("A{slash}B"), "A/B")

    def test_split_is_stable(self):
        self.assertEqual(split_of("abc"), split_of("abc"))
        counts = [split_of(f"k{i}") for i in range(2000)]
        self.assertTrue(0.05 < counts.count("test") / 2000 < 0.15)

    def test_grounding(self):
        rec = {"family": "gullwing", "dimensions_mm": {
            "pitch": {"min": 0.65, "nom": 0.65, "max": 0.65}, "body_size_x": {"min": 4.3, "nom": 4.4, "max": 4.5},
            "body_size_y": {"min": 4.9, "nom": 5.0, "max": 5.1}, "lead_width": {"min": 0.19, "nom": None, "max": 0.3}}}
        page = "e 0.65 BSC\nD 4.90 5.00 5.10\nE1 4.30 4.40 4.50\nb 0.19 - 0.30"
        units, values, n = ground_dims(rec, page)
        self.assertEqual((units, n), ("mm", 4))
        self.assertEqual(values["pitch"], [None, 0.65, None])
        self.assertIsNone(ground_dims(rec, "e 0.65 BSC\nb 0.19 0.30"))   # no body size on the page: not used
        self.assertEqual(ground_pins([("1", "VDD"), ("2", "GND")], "1 VDD supply 2 GND ground"), 1.0)

    @unittest.skipUnless(FP.exists() and SYM.exists(), "datasets not built")
    def test_synthetic_answers_are_on_the_page(self):
        rng = random.Random(3)
        recs = [json.loads(line) for line in FP.read_text().splitlines()]
        recs = [r for r in recs if r.get("family") in ("gullwing", "no_lead") and r.get("device_type")]
        found = total = 0
        for rec in rng.sample(recs, 150):
            s = synth_dims(rec, rng)
            if not s:
                continue
            text = s["messages"][1]["content"].split("Page text:\n", 1)[1]
            nums = page_numbers(text)
            obj = json.loads(s["messages"][2]["content"])
            for k, v in obj.items():
                if k == "units":
                    continue
                for x in v:
                    if x is not None:
                        total += 1
                        found += any(abs(x - n) < 1e-6 for n in nums)
        self.assertGreater(found / total, 0.85)       # the rest: min/max implied by "nom ± tol" callouts
        sym = [json.loads(line) for line in SYM.read_text().splitlines()[:3000]]
        for rec in rng.sample(sym, 100):
            s = synth_pins(rec, rng)
            if not s:
                continue
            text = s["messages"][1]["content"]
            pins = json.loads(s["messages"][2]["content"])["pins"]
            self.assertEqual(ground_pins([tuple(p) for p in pins], text), 1.0, s["id"])


if __name__ == "__main__":
    unittest.main()
