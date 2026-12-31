"""SDRAM on the STM32 FMC, and USB on parts with an OTG FS block."""
import copy
import unittest

from pcbai.kicadlib import symbol_dir

HAVE_LIBS = symbol_dir() is not None

SPEC = {
    "name": "sdram_node",
    "board": {"layers": 6, "size_mm": [60, 45]},
    "fab": "jlcpcb_multilayer",
    "power": {"input": "USB-C 5 V, sink only", "rails": [{"name": "+3V3", "voltage": 3.3, "current_a": 0.8}]},
    "parts": [
        {"ref": "U1", "mpn": "STM32F746IGK6", "role": "MCU"},
        {"ref": "U2", "mpn": "TPS62130", "role": "3.3 V buck"},
        {"ref": "J1", "mpn": "USB4105-GF-A", "role": "USB-C receptacle"},
        {"ref": "U3", "mpn": "IS42S16400J-7TL", "role": "SDRAM"},
    ],
    "interfaces": [{"type": "SWD", "connector": "TC2030"}, {"type": "USB2", "diff_pair_ohm": 90}],
    "constraints": {"passive_size": "0402", "connectors_on_edge": ["J1"]},
}


@unittest.skipUnless(HAVE_LIBS, "KiCad symbol library needed")
class TestSdram(unittest.TestCase):
    def test_every_pin_on_its_fmc_function(self):
        from pcbai.design import build_circuit
        d = build_circuit(copy.deepcopy(SPEC))
        self.assertEqual(d.warnings, [])
        nets = {n for n in d.circ.nets if n.startswith("SDRAM_")}
        self.assertEqual(len(nets), 38)          # 16 data, 12 address, 2 bank, 2 masks, CLK/CKE/CS/RAS/CAS/WE
        alts = d.circ.parts["U1"].alternates
        for net in nets:
            mcu_pins = [pin for ref, pin in d.circ.nets[net] if ref == "U1"]
            self.assertEqual(len(mcu_pins), 1, net)
            self.assertTrue(alts[mcu_pins[0]].startswith("FMC_"), (net, alts[mcu_pins[0]]))
        self.assertEqual(alts[next(p for r, p in d.circ.nets["SDRAM_CLK"] if r == "U1")], "FMC_SDCLK")
        groups = {g["name"]: g for g in d.length_groups}
        self.assertEqual(set(groups), {"SDRAM data", "SDRAM address/command"})
        for g in groups.values():
            self.assertIn("SDRAM_CLK", g["nets"])
        self.assertIn("SDRAM_D15", groups["SDRAM data"]["nets"])
        self.assertIn("SDRAM_A11", groups["SDRAM address/command"]["nets"])

    def test_mcu_without_fmc_is_refused(self):
        from pcbai.design import DesignError, build_circuit
        spec = copy.deepcopy(SPEC)
        spec["parts"][0]["mpn"] = "STM32G474VEH6"
        with self.assertRaises(DesignError):
            build_circuit(spec)

    def test_otg_fs_pins_serve_usb(self):
        from pcbai.design import build_circuit
        spec = copy.deepcopy(SPEC)
        spec["parts"] = [p for p in spec["parts"] if p["ref"] != "U3"]
        spec["parts"][0]["mpn"] = "STM32L476QGI6"
        d = build_circuit(spec)
        alts = d.circ.parts["U1"].alternates
        dp = next(p for r, p in d.circ.nets["USB_D+"] if r == "U1")
        self.assertEqual(alts[dp], "USB_OTG_FS_DP")


if __name__ == "__main__":
    unittest.main()
