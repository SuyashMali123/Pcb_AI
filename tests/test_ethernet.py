"""Ethernet (W5500 + MagJack), differential pairs found by name, series parts on a pair."""
import tempfile
import unittest
from pathlib import Path

from pcbai.kicadlib import symbol_dir
from pcbai.pcb import find_pairs

HAVE_LIBS = symbol_dir() is not None

ETH_SPEC = {
    "name": "eth_node",
    "board": {"layers": 4, "size_mm": [60, 50]},
    "fab": "jlcpcb_4layer",
    "power": {"input": "USB-C 5 V, sink only", "rails": [{"name": "+3V3", "voltage": 3.3, "current_a": 0.6}]},
    "parts": [
        {"ref": "U1", "mpn": "STM32G0B1CBT6", "role": "MCU"},
        {"ref": "U2", "mpn": "TPS62130", "role": "3.3 V buck"},
        {"ref": "J1", "mpn": "USB4105-GF-A", "role": "USB-C receptacle"},
        {"ref": "U3", "mpn": "W5500", "role": "Ethernet controller"},
    ],
    "interfaces": [{"type": "Ethernet", "edge": "left"}],
    "constraints": {"passive_size": "0402", "connectors_on_edge": ["J1"]},
}


class TestFindPairs(unittest.TestCase):
    def test_known_buses_and_names(self):
        nets = ["USB_D+", "USB_D-", "ETH_TX_P", "ETH_TX_N", "LVDS_CLK+", "LVDS_CLK-", "PCIE_RX0_P", "PCIE_RX0_N",
                "MIPI_D0P", "MIPI_D0N", "GND", "VCAP", "VCAN", "SWP"]
        got = {(p, n): (z, k) for p, n, z, k in find_pairs(nets, {})}
        self.assertEqual(got[("USB_D+", "USB_D-")], (90.0, "USB"))
        self.assertEqual(got[("ETH_TX_P", "ETH_TX_N")], (100.0, "ETH"))
        self.assertEqual(got[("LVDS_CLK+", "LVDS_CLK-")], (100.0, "LVDS"))
        self.assertEqual(got[("PCIE_RX0_P", "PCIE_RX0_N")], (85.0, "PCIE"))
        self.assertEqual(got[("MIPI_D0P", "MIPI_D0N")], (100.0, "MIPI"))
        flat = {n for pn in got for n in pn}
        self.assertFalse({"VCAP", "VCAN", "GND", "SWP"} & flat)     # look-alikes are not pairs

    def test_spec_pairs_win_and_nets_are_used_once(self):
        got = find_pairs(["A_P", "A_N", "SIG1", "SIG2"], {"diff_pairs": [{"p": "SIG1", "n": "SIG2", "z": 50,
                                                                           "kind": "custom"}]})
        self.assertIn(("SIG1", "SIG2", 50.0, "CUSTOM"), got)
        self.assertIn(("A_P", "A_N", 100.0, "DIFF"), got)
        self.assertEqual(len({n for t in got for n in t[:2]}), 4)


@unittest.skipUnless(HAVE_LIBS, "KiCad libraries not installed")
class TestEthernetDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pcbai.design import build_circuit
        cls.d = build_circuit(ETH_SPEC)

    def test_reference_values(self):
        c = self.d.circ
        vals = {r: p.value for r, p in c.parts.items()}

        def between(a, b):
            return sorted(vals[r] for r, p in c.parts.items() if r[0] in "RC" and
                          {n for n, pins in c.nets.items() for ref, _ in pins if ref == r} == {a, b})
        self.assertEqual(between("ETH_EXRES", "GND"), ["12.4k"])
        self.assertEqual(between("ETH_TOCAP", "GND"), ["4.7u"])
        self.assertEqual(between("ETH_1V2O", "GND"), ["10n"])
        self.assertEqual(between("ETH_TX_P", "+3V3A"), ["49.9"])
        self.assertEqual(between("ETH_RX_N", "ETH_RXT"), ["49.9"])
        self.assertEqual(between("ETH_RX_P", "ETH_RD_P"), ["6.8n"])      # centre tap isolated from RX
        self.assertEqual(between("+3V3A", "ETH_CT"), ["10"])

    def test_pins(self):
        c = self.d.circ
        self.assertIn(("U3", "2"), c.nets["ETH_TX_P"])
        self.assertIn(("U3", "1"), c.nets["ETH_TX_N"])
        for pin in ("38", "39", "40", "41", "42"):                      # RSVD to ground (reference)
            self.assertIn(("U3", pin), c.nets["GND"])
        j = next(r for r, p in c.parts.items() if "RJ45" in p.lib_id)
        self.assertIn((j, "1"), c.nets["ETH_TX_P"])
        self.assertIn((j, "3"), c.nets["ETH_RD_P"])
        self.assertIn((j, "4"), c.nets["ETH_CT"])
        self.assertEqual(self.d.edge_parts[j], "left")
        self.assertIn(j, self.d.no_plane_under)
        alts = set(c.parts["U1"].alternates.values())
        self.assertTrue(any(a.startswith("SPI") and "SCK" in a for a in alts), alts)
        for net in ("ETH_CS", "ETH_INT", "ETH_RST"):
            self.assertTrue(any(ref == "U1" for ref, _ in c.nets[net]), net)

    def test_erc_clean(self):
        from pcbai.schematic import run_erc, write_schematic
        with tempfile.TemporaryDirectory() as tmp:
            sch = write_schematic(self.d.circ, Path(tmp) / "eth_node.kicad_sch")
            violations, _log = run_erc(sch)
        self.assertEqual([v for v in violations if v["severity"] == "error"], [])

    def test_pairs_planned(self):
        got = {(p, n): k for p, n, _z, k in find_pairs(self.d.circ.nets, self.d.spec)}
        for line in ("TX", "RX", "RD"):
            self.assertEqual(got[(f"ETH_{line}_P", f"ETH_{line}_N")], "ETH")


@unittest.skipUnless(HAVE_LIBS, "KiCad libraries not installed")
class TestEthernetRequest(unittest.TestCase):
    def test_words_add_the_controller(self):
        from pcbai.request import parse_request
        r = parse_request("4 layer 60x50 mm board, STM32G0B1CBT6 with USB-C power, Ethernet and SWD")
        roles = {p["role"]: p["mpn"] for p in r.spec["parts"]}
        self.assertEqual(roles["Ethernet controller"], "W5500")
        self.assertIn({"type": "ETHERNET", "edge": "left"}, r.spec["interfaces"])
        self.assertFalse([n for n in r.notes if "no recipe" in n])


if __name__ == "__main__":
    unittest.main()
