"""Ethernet (W5500, ENC28J60, LAN8720A + MagJack), differential pairs found by name."""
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


def _spec(name, mcu, chip, role):
    return {
        "name": name,
        "board": {"layers": 4, "size_mm": [70, 55]},
        "fab": "jlcpcb_4layer",
        "power": {"input": "USB-C 5 V, sink only", "rails": [{"name": "+3V3", "voltage": 3.3, "current_a": 0.6}]},
        "parts": [
            {"ref": "U1", "mpn": mcu, "role": "MCU"},
            {"ref": "U2", "mpn": "TPS62130", "role": "3.3 V buck"},
            {"ref": "J1", "mpn": "USB4105-GF-A", "role": "USB-C receptacle"},
            {"ref": "U3", "mpn": chip, "role": role},
        ],
        "interfaces": [{"type": "SWD", "connector": "TC2030"}, {"type": "Ethernet", "edge": "left"}],
        "constraints": {"passive_size": "0402", "connectors_on_edge": ["J1"]},
    }


def _between(c):
    vals = {r: p.value for r, p in c.parts.items()}

    def f(a, b):
        return sorted(vals[r] for r, p in c.parts.items() if r[0] in "RCL" and
                      {n for n, pins in c.nets.items() for ref, _ in pins if ref == r} == {a, b})
    return f


def _check_schematic(tc, circ, name):
    """ERC without errors, and the schematic's own netlist is the circuit's."""
    from pcbai.kicad import kicad_cli_command
    if not kicad_cli_command():
        tc.skipTest("kicad-cli not installed")
    from pcbai.schematic import compare_netlists, export_netlist, run_erc, write_schematic
    build = Path(__file__).resolve().parents[1] / "build"
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        sch = write_schematic(circ, Path(tmp) / f"{name}.kicad_sch")
        violations, _ = run_erc(sch)
        tc.assertEqual([v for v in violations if v["severity"] == "error"], [])
        tc.assertEqual(compare_netlists(circ, export_netlist(sch)), [])


class TestMicrochipNames(unittest.TestCase):
    def test_grade_and_package(self):
        from pcbai.kicadlib import _microchip_form
        self.assertEqual(_microchip_form("ENC28J60-I/SS"), "ENC28J60-SS")
        self.assertEqual(_microchip_form("ENC28J60T-I/SO"), "ENC28J60T-SO")
        self.assertEqual(_microchip_form("ENC28J60/SP"), "ENC28J60-SP")
        self.assertEqual(_microchip_form("STM32F407VGT6"), "")

    @unittest.skipUnless(HAVE_LIBS, "KiCad libraries not installed")
    def test_symbols_found(self):
        from pcbai.kicadlib import find_symbol
        self.assertEqual(find_symbol("ENC28J60-I/SS")[0][1], "Interface_Ethernet:ENC28J60x-SS")
        self.assertEqual(find_symbol("LAN8720A-CP-TR")[0][1], "Interface_Ethernet:LAN8720A")


@unittest.skipUnless(HAVE_LIBS, "KiCad libraries not installed")
class TestEnc28j60Design(unittest.TestCase):
    """Microchip DS39662E figure 2-4 with the errata (DS80349) LED note."""
    @classmethod
    def setUpClass(cls):
        from pcbai.design import build_circuit
        cls.d = build_circuit(_spec("enc_node", "STM32G0B1CBT6", "ENC28J60-I/SO", "Ethernet controller"))

    def test_reference_values(self):
        b = _between(self.d.circ)
        self.assertEqual(b("ETH_RBIAS", "GND"), ["2.32k"])        # rev B5/B7
        self.assertEqual(b("ETH_VCAP", "GND"), ["10u"])
        self.assertEqual(b("ETH_XI", "GND"), ["27p"])            # 18 pF crystal: 2 x (18 - 4) pF
        self.assertEqual(b("ETH_CT", "ETH_TX_P"), ["49.9"])
        self.assertEqual(b("ETH_RXT", "ETH_RX_N"), ["49.9"])
        self.assertEqual(b("ETH_RXT", "GND"), ["100n"])
        self.assertEqual(b("ETH_LEDA_A", "GND"), ["10k"])         # errata: keeps the LED pin's level
        self.assertEqual(b("+3V3", "ETH_CS"), ["10k"])

    def test_supplies_and_spi(self):
        c = self.d.circ
        for pin in ("15", "19", "20", "25", "28"):
            self.assertIn(("U3", pin), c.nets["+3V3"])
        caps = [r for r, p in c.parts.items() if r[0] == "C" and p.value == "100n" and
                {n for n, pins in c.nets.items() for ref, _ in pins if ref == r} == {"+3V3", "GND"}]
        self.assertGreaterEqual(len(caps), 5 + 1)                # one per ENC28J60 VDD pin, plus the MCU's
        for net in ("ETH_SCK", "ETH_MISO", "ETH_MOSI", "ETH_CS", "ETH_INT", "ETH_RST"):
            self.assertTrue(any(ref == "U1" for ref, _ in c.nets[net]), net)

    def test_schematic_matches_circuit(self):
        _check_schematic(self, self.d.circ, "enc_node")


@unittest.skipUnless(HAVE_LIBS, "KiCad libraries not installed")
class TestLan8720Design(unittest.TestCase):
    """Microchip LAN8720A data sheet rev 1.4: RMII, REF_CLK out, active-high LEDs."""
    @classmethod
    def setUpClass(cls):
        from pcbai.design import build_circuit
        cls.d = build_circuit(_spec("lan_node", "STM32F407VGT6", "LAN8720A-CP-TR", "Ethernet PHY"))

    def test_reference_values(self):
        b = _between(self.d.circ)
        self.assertEqual(b("ETH_RBIAS", "GND"), ["12.1k"])
        self.assertEqual(b("ETH_VDDCR", "GND"), ["1u", "470p"])
        self.assertEqual(b("ETH_LED2", "GND"), ["10k"])           # nINTSEL strap: REF_CLK out
        self.assertEqual(b("ETH_REFCLKO", "ETH_REF_CLK"), ["22"])
        self.assertEqual(b("+3V3", "ETH_MDIO"), ["1.5k"])
        for line in ("TX_P", "TX_N", "RX_P", "RX_N"):
            self.assertEqual(b("ETH_CT", f"ETH_{line}"), ["49.9"])

    def test_rmii_to_the_mcu(self):
        c = self.d.circ
        self.assertTrue(self.d.interfaces["ETH"]["rmii"])
        alts = c.parts["U1"].alternates
        for net in ("ETH_REF_CLK", "ETH_CRS_DV", "ETH_TX_EN", "ETH_TXD0", "ETH_TXD1", "ETH_RXD0", "ETH_RXD1",
                    "ETH_MDIO", "ETH_MDC"):
            pin = next((pin for ref, pin in c.nets[net] if ref == "U1"), None)
            self.assertIsNotNone(pin, net)
            self.assertIn(net.split("_", 1)[1].replace("REF_CLK", "REF_CLK"), alts.get(pin, ""), net)
        self.assertIn(("U3", "6"), c.nets["ETH_VDDCR"])           # the core regulator is not on +3V3

    def test_mcu_core_regulator_pins(self):
        c = self.d.circ
        b = _between(c)
        self.assertEqual(b("VCAP1", "GND"), ["2.2u"])              # ST AN4488: 2.2 uF per VCAP pin
        self.assertEqual(b("VCAP2", "GND"), ["2.2u"])
        boot0 = next(n for n, pins in c.nets.items() for ref, pin in pins
                     if ref == "U1" and pin == "94")               # LQFP100 BOOT0
        self.assertEqual(_between(c)(boot0, "GND"), ["10k"])

    def test_schematic_matches_circuit(self):
        _check_schematic(self, self.d.circ, "lan_node")            # VDDCR stays apart from +3V3

    def test_needs_rmii_clock_on_the_mcu(self):
        from pcbai.design import DesignError, build_circuit
        with self.assertRaises(DesignError):
            build_circuit(_spec("lan_g0", "STM32G0B1CBT6", "LAN8720A-CP-TR", "Ethernet PHY"))


@unittest.skipUnless(HAVE_LIBS, "KiCad libraries not installed")
class TestSharedFunctionNames(unittest.TestCase):
    def test_f4_swd_names(self):
        from pcbai.design import build_circuit, mcu_functions
        d = build_circuit(_spec("lan_node", "STM32F407VGT6", "LAN8720A-CP-TR", "Ethernet PHY"))
        f = mcu_functions(d)
        self.assertEqual(f["SYS_SWDIO"], f["SYS_JTMS"])            # 'SYS_JTMS-SWDIO' answers to both
        self.assertEqual(f["SYS_SWCLK"], f["SYS_JTCK"])


@unittest.skipUnless(HAVE_LIBS, "KiCad libraries not installed")
class TestEthernetRequest(unittest.TestCase):
    def test_words_add_the_controller(self):
        from pcbai.request import parse_request
        r = parse_request("4 layer 60x50 mm board, STM32G0B1CBT6 with USB-C power, Ethernet and SWD")
        roles = {p["role"]: p["mpn"] for p in r.spec["parts"]}
        self.assertEqual(roles["Ethernet controller"], "W5500")
        self.assertIn({"type": "ETHERNET", "edge": "left"}, r.spec["interfaces"])
        self.assertFalse([n for n in r.notes if "no recipe" in n])

    def test_other_chips_by_name(self):
        from pcbai.request import parse_request
        r = parse_request("4 layer 60x50 board, STM32G0B1CBT6, USB-C power, ENC28J60 Ethernet")
        roles = {p["role"]: p["mpn"] for p in r.spec["parts"]}
        self.assertEqual(roles["Ethernet controller"], "ENC28J60-I/SO")
        self.assertNotIn("W5500", roles.values())
        self.assertTrue([n for n in r.notes if "ENC28J60-I/SO" in n])
        r = parse_request("4 layer 70x55 board, STM32F407VGT6, USB-C power, LAN8720 Ethernet")
        roles = {p["role"]: p["mpn"] for p in r.spec["parts"]}
        self.assertEqual(roles["Ethernet PHY"], "LAN8720A")
        r = parse_request("4 layer 70x55 board, STM32F407VGT6, USB-C power, Ethernet over RMII")
        roles = {p["role"]: p["mpn"] for p in r.spec["parts"]}
        self.assertEqual(roles["Ethernet PHY"], "LAN8720A")
        self.assertIn({"type": "ETHERNET", "edge": "left"}, r.spec["interfaces"])


if __name__ == "__main__":
    unittest.main()
