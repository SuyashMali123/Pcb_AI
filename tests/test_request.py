import unittest

from pcbai.kicadlib import footprint_from_filters, symbol_dir
from pcbai.pcb import power_track_width

HAVE_LIBS = symbol_dir() is not None


class TestWidths(unittest.TestCase):
    def test_ipc2221_outer_1oz(self):
        self.assertEqual(power_track_width(0.3), 0.3)       # floor
        self.assertEqual(power_track_width(1.0), 0.35)
        self.assertEqual(power_track_width(2.0), 0.8)
        self.assertEqual(power_track_width(10.0), 1.0)      # cap: use a pour above that


@unittest.skipUnless(HAVE_LIBS, "KiCad libraries not installed")
class TestRequest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pcbai.request import parse_request
        cls.parse = staticmethod(parse_request)

    def test_example_wording_gives_the_example_spec(self):
        r = self.parse("4 layer 50x40 mm USB-C powered sensor node: STM32G0B1CBT6 MCU, TPS62130 buck to "
                       "3.3 V 1 A, SHT40-AD1B humidity sensor on I2C, USB data to the MCU, SWD over "
                       "Tag-Connect, 4 M3 mounting holes, 0402 passives", name="n")
        s = r.spec
        self.assertEqual(r.unknown, [])
        self.assertEqual(s["board"]["layers"], 4)
        self.assertEqual(s["board"]["size_mm"], [50.0, 40.0])
        self.assertEqual(s["board"]["mounting_holes"], {"count": 4, "diameter_mm": 3.2, "inset_mm": 3.5})
        roles = {p["mpn"]: p["role"] for p in s["parts"]}
        self.assertEqual(roles, {"STM32G0B1CBT6": "MCU", "TPS62130": "3.3 V buck",
                                 "SHT40-AD1B": "humidity sensor", "USB4105-GF-A": "USB-C receptacle"})
        self.assertEqual(s["power"]["rails"], [{"name": "+3V3", "voltage": 3.3, "current_a": 1.0}])
        self.assertEqual([i["type"] for i in s["interfaces"]], ["USB2", "I2C", "SWD"])
        self.assertEqual(s["interfaces"][2]["connector"], "Tag-Connect TC2030")
        self.assertEqual(s["constraints"]["connectors_on_edge"], ["J1"])

    def test_defaults_are_announced(self):
        r = self.parse("USB-C board with STM32G031K8T6 and 24LC256 EEPROM")
        mpns = [p["mpn"] for p in r.spec["parts"]]
        self.assertIn("24LC256", mpns)                       # leading digit: still a part number
        self.assertIn("AP2112K-3.3", mpns)                   # regulator chosen for the missing rail
        notes = " ".join(r.notes)
        for word in ("layers not given", "size not given", "AP2112K-3.3", "power only", "debug header"):
            self.assertIn(word, notes)
        self.assertEqual(r.spec["board"]["layers"], 2)
        self.assertEqual(r.spec["constraints"]["passive_size"], "0603")

    def test_unknown_parts_are_never_dropped(self):
        r = self.parse("2 layer 30x30 mm board with STM32G031K8T6 and XQZ9999ABC")
        self.assertTrue(any(u.startswith("XQZ9999ABC") for u in r.unknown))
        self.assertTrue(any("pcbai part" in u for u in r.unknown))

    def test_layer_counts(self):
        r = self.parse("8 layer 60x50 mm board with STM32G031K8T6")
        b = r.spec["board"]
        self.assertEqual((b["layers"], b["stackup"]), (8, "SIG-GND-SIG-PWR-GND-SIG-GND-SIG"))
        self.assertEqual(r.spec["fab"], "jlcpcb_multilayer")
        for asked, got in ((5, 6), (12, 10), (10, 10)):
            r = self.parse(f"{asked}-layer 50x40 mm board with STM32G031K8T6")
            self.assertEqual(r.spec["board"]["layers"], got)
            self.assertEqual(asked != got, any("not a supported stack-up" in n for n in r.notes))

    def test_not_parts(self):
        r = self.parse("2 layer 40x30 mm, STM32G031K8T6, I2C, SWD, M3 holes, 0603, 3V3 rail")
        self.assertEqual([p["mpn"] for p in r.spec["parts"]], ["STM32G031K8T6"])
        self.assertEqual(r.unknown, [])


@unittest.skipUnless(HAVE_LIBS, "KiCad libraries not installed")
class TestFootprintFromFilters(unittest.TestCase):
    F = "DIP*W7.62mm* SOIC*3.9x4.9mm* TSSOP*4.4x3mm*P0.65mm* DFN*3x2mm*P0.5mm*"

    def test_pin_count_and_ordering_code(self):
        self.assertEqual(footprint_from_filters(self.F, "24LC256", 8)[0], "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm")
        self.assertEqual(footprint_from_filters(self.F, "24LC256-I/ST", 8)[0], "Package_SO:TSSOP-8_4.4x3mm_P0.65mm")
        self.assertEqual(footprint_from_filters(self.F, "24LC256-I/P", 8)[0], "Package_DIP:DIP-8_W7.62mm")
        self.assertIsNone(footprint_from_filters("", "X", 8))


if __name__ == "__main__":
    unittest.main()
