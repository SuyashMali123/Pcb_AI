"""Design spec (YAML) -> circuit -> KiCad schematic, checked with ERC and netlist.

The spec names the main parts and their roles (MCU, buck, USB-C, I2C sensor, ...),
the rails and the interfaces. This module turns that into a complete circuit:

  * every part is looked up in KiCad's libraries (symbol by part number, footprint by
    the symbol's default or by the part number), or in the project's pcbai library made
    by `python -m pcbai part`;
  * each role is expanded with its standard support circuit (decoupling, pull-ups,
    feedback dividers, CC resistors, ESD, reset); values are computed, not guessed, and
    the calculation is written on the sheet;
  * MCU pins for I2C/USB/SWD/SPI/UART are assigned from the alternate functions in the
    KiCad symbol, so no pin map is typed by hand;
  * every pin ends up on a net or behind a no-connect flag, otherwise it is an error.

Support circuits are written as recipes (functions) per part family. A part without a
recipe gets the generic treatment (power pins to rails with 100 nF each, named signal
pins to interface nets) and a warning; the trained model is meant to write recipes for
new parts from their datasheets later.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from pcbai.kicadlib import footprint_from_filters, find_footprint, find_symbol, footprint_attrs
from pcbai.schematic import Circuit, SchematicError, SymbolLibrary
from pcbai.sexpr import find, find_all, walk

E96 = [1.00, 1.02, 1.05, 1.07, 1.10, 1.13, 1.15, 1.18, 1.21, 1.24, 1.27, 1.30, 1.33, 1.37, 1.40, 1.43, 1.47,
       1.50, 1.54, 1.58, 1.62, 1.65, 1.69, 1.74, 1.78, 1.82, 1.87, 1.91, 1.96, 2.00, 2.05, 2.10, 2.15, 2.21,
       2.26, 2.32, 2.37, 2.43, 2.49, 2.55, 2.61, 2.67, 2.74, 2.80, 2.87, 2.94, 3.01, 3.09, 3.16, 3.24, 3.32,
       3.40, 3.48, 3.57, 3.65, 3.74, 3.83, 3.92, 4.02, 4.12, 4.22, 4.32, 4.42, 4.53, 4.64, 4.75, 4.87, 4.99,
       5.11, 5.23, 5.36, 5.49, 5.62, 5.76, 5.90, 6.04, 6.19, 6.34, 6.49, 6.65, 6.81, 6.98, 7.15, 7.32, 7.50,
       7.68, 7.87, 8.06, 8.25, 8.45, 8.66, 8.87, 9.09, 9.31, 9.53, 9.76]
METRIC = {"0201": "0603Metric", "0402": "1005Metric", "0603": "1608Metric", "0805": "2012Metric",
          "1206": "3216Metric", "1210": "3225Metric"}
SIZE_ORDER = ["0201", "0402", "0603", "0805", "1206", "1210"]
GROUND_PIN = re.compile(r"^(GND|VSS|AGND|PGND|DGND|EP|PAD|VSSA)\d*$", re.I)
SUPPLY_PIN = re.compile(r"^(VDD|VCC|VBAT|VDDA|VDDIO|VREF\+|AVDD|DVDD|VIO|V\+)\w*$", re.I)


class DesignError(RuntimeError):
    pass


# ------------------------------------------------------------------------ values

def e96(value: float) -> float:
    exp = math.floor(math.log10(value))
    mant = value / 10 ** exp
    best = min(E96 + [10.0], key=lambda m: abs(math.log(m / mant)))
    return round(best * 10 ** exp, 12)


def fmt(value: float, unit: str) -> str:
    """KiCad-style value: 4.7u, 100n, 316k, 5.1k, 1M (unit letter dropped for R and C)."""
    for factor, prefix in ((1e6, "M"), (1e3, "k"), (1, ""), (1e-3, "m"), (1e-6, "u"), (1e-9, "n"), (1e-12, "p")):
        if value >= factor * 0.999:
            num = value / factor
            text = f"{num:.3g}"
            if unit == "R" and prefix == "":
                return text
            return text + prefix + ("H" if unit == "H" else "")
    return f"{value:g}"


def parse_value(text: str) -> float:
    m = re.fullmatch(r"\s*([\d.]+)\s*([pnumkM]?)\w*\s*", str(text))
    if not m:
        raise DesignError(f"cannot read value {text!r}")
    return float(m.group(1)) * {"p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3, "k": 1e3, "M": 1e6, "": 1}[m.group(2)]


# ------------------------------------------------------------------------ context

@dataclass
class Design:
    spec: dict
    circ: Circuit
    passive: str = "0402"
    rails: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    mcu: str | None = None
    used_pins: set[str] = field(default_factory=set)
    interfaces: dict[str, dict] = field(default_factory=dict)
    block_notes: dict[str, list[str]] = field(default_factory=dict)
    edge_parts: dict[str, str] = field(default_factory=dict)     # ref -> board edge (top/bottom/left/right)
    length_groups: list[dict] = field(default_factory=list)      # {name, nets, tolerance_mm}: matched after routing
    no_plane_under: list[str] = field(default_factory=list)      # parts with no plane/pour beneath (magnetics)

    # passives -----------------------------------------------------------
    def size_for(self, kind: str, value: float) -> str:
        size = self.passive
        if kind == "C":
            if value > 1.01e-6:
                size = max(size, "0603", key=SIZE_ORDER.index)
            if value > 4.8e-6:
                size = max(size, "0805", key=SIZE_ORDER.index)
        return size

    def R(self, value: float, block: str, net_a: str, net_b: str, tol: str = "1%") -> str:
        ref = self.circ.add("R", "Device:R", fmt(value, "R"),
                            f"Resistor_SMD:R_{self.size_for('R', value)}_{METRIC[self.size_for('R', value)]}",
                            block, Tolerance=tol)
        self._wire2(ref, net_a, net_b)
        return ref

    def C(self, value: float, block: str, net_a: str, net_b: str, voltage: float | None = None) -> str:
        size = self.size_for("C", value)
        fields = {"Voltage": f"{voltage:g}V"} if voltage else {}
        if value >= 1e-6:
            fields["Dielectric"] = "X5R"
        elif value >= 1e-9:
            fields["Dielectric"] = "X7R"
        else:
            fields["Dielectric"] = "C0G"
        ref = self.circ.add("C", "Device:C", fmt(value, "C"), f"Capacitor_SMD:C_{size}_{METRIC[size]}", block, **fields)
        self._wire2(ref, net_a, net_b)
        return ref

    def _wire2(self, ref: str, net_a: str | None, net_b: str | None) -> None:
        if net_a:
            self.circ.connect(net_a, (ref, "1"))
        if net_b:
            self.circ.connect(net_b, (ref, "2"))

    def rating(self, net: str) -> float:
        """Capacitor voltage rating for a net: at least twice the rail, standard step."""
        v = self.rails.get(net, 5.0)
        return next(s for s in (6.3, 10, 16, 25, 35, 50, 100) if s >= 1.8 * v)

    def note(self, block: str, text: str) -> None:
        self.block_notes.setdefault(block, []).append(text)


# ------------------------------------------------------------------------ parts

def resolve_part(d: Design, entry: dict) -> tuple[str, str]:
    """(lib_id, footprint) for a spec part, from KiCad's libraries or the project library."""
    mpn = entry.get("mpn", "")
    if entry.get("symbol"):
        lib_id = entry["symbol"]
    else:
        hits = find_symbol(mpn)
        if not hits:
            lib_id = ""
        else:
            lib_id = hits[0][1]
            if len(hits) > 1 and hits[1][0] == hits[0][0]:
                d.warnings.append(f"{entry.get('ref')}: several symbols match {mpn}: "
                                  + ", ".join(h[1] for h in hits[:4]) + f"; using {lib_id}")
    fp = entry.get("footprint", "")
    if not fp:
        base = re.split(r"[-_]", mpn)[0]
        fps = find_footprint(base) if len(base) >= 5 else []
        if fps:
            fp = fps[0]
    return lib_id, fp


ROLE_RECIPES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"usb.?c", re.I), "usb_c"),
    (re.compile(r"\bbuck\b|step.?down", re.I), "buck"),
    (re.compile(r"\bldo\b|linear reg", re.I), "ldo"),
    (re.compile(r"\bmcu\b|microcontroller", re.I), "mcu"),
    (re.compile(r"\bcan\b.*transceiver|can.?fd|can bus|\bcan\b", re.I), "can"),
    (re.compile(r"rs.?485|rs.?422", re.I), "rs485"),
    (re.compile(r"ethernet|\bw5500\b|\bmac\b|\bphy\b", re.I), "ethernet"),
    (re.compile(r"\bsdram\b|\bdram\b|\bram\b", re.I), "sdram"),
    (re.compile(r"sensor|eeprom|i2c", re.I), "i2c_device"),
]


def recipe_for(role: str) -> str:
    for rx, name in ROLE_RECIPES:
        if rx.search(role):
            return name
    return "generic"


# ------------------------------------------------------------------------ MCU pins

def _strip_alt(name: str) -> tuple[str, str | None]:
    m = re.fullmatch(r"(\S+)\s*\((\w+)\)", name)
    return (m.group(1), m.group(2)) if m else (name, None)


def mcu_functions(d: Design) -> dict[str, list[tuple[str, str]]]:
    """function (I2C1_SCL) -> [(pin number, exact alternate name)], plain alternates first."""
    sym = d.circ.lib().get(d.circ.parts[d.mcu].lib_id)
    out: dict[str, list[tuple[str, str]]] = {}
    for pin in walk(sym.node, "pin"):
        num = str(find(pin, "number")[1])
        for alt in find_all(pin, "alternate"):
            func, remap = _strip_alt(str(alt[1]))
            out.setdefault(func, []).append((num, str(alt[1])))
            # shared functions under each name: F4/F7 'SYS_JTMS-SWDIO' is also SYS_SWDIO
            m = re.fullmatch(r"([A-Z]+_)(\w+)-(\w+)", func)
            if m:
                for name in (m.group(2), m.group(3)):
                    out.setdefault(m.group(1) + name, []).append((num, str(alt[1])))
    # parts with a full-speed OTG block instead of the device-only USB block (L4, F4, F7, H7) use it
    # as a device on the same two pins: USB_OTG_FS_DP/DM count as USB_DP/DM
    for k in ("DP", "DM"):
        if f"USB_{k}" not in out and f"USB_OTG_FS_{k}" in out:
            out[f"USB_{k}"] = list(out[f"USB_OTG_FS_{k}"])
    for func in out:
        out[func].sort(key=lambda t: ("(" in t[1], int(t[0]) if t[0].isdigit() else 0))
    return out


# functions with one fixed pin each: a peripheral that can sit elsewhere keeps off those pins
SCARCE_FUNCS = {"USB_DP", "USB_DM", "SYS_SWDIO", "SYS_SWCLK", "SYS_JTMS", "SYS_JTCK", "RCC_OSC_IN", "RCC_OSC_OUT",
                "RCC_OSC32_IN", "RCC_OSC32_OUT", "ETH_REF_CLK"}


def assign_pins(d: Design, patterns: list[str], label: str) -> dict[str, tuple[str, str]]:
    """Find one peripheral instance providing every function in patterns ('I2C{n}_SCL').

    Returns {pattern: (pin number, alternate)} using pins not used yet."""
    funcs = mcu_functions(d)
    pin_funcs: dict[str, set[str]] = {}
    for func, opts in funcs.items():
        for p_, _a in opts:
            pin_funcs.setdefault(p_, set()).add(func)

    def scarce(pin: str, name: str) -> bool:     # the pin is the only way to some other fixed function
        return name not in SCARCE_FUNCS and bool(pin_funcs.get(pin, set()) & SCARCE_FUNCS)
    best = None                       # the instance that needs the fewest fixed-function pins
    for n in ["", *range(1, 10)]:
        got: dict[str, tuple[str, str]] = {}
        taken = set(d.used_pins)
        for pat in patterns:
            name = pat.format(n=n)
            opts = sorted(funcs.get(name, []), key=lambda t: scarce(t[0], name))
            choice = next(((p, a) for p, a in opts if p not in taken), None)
            if choice is None:
                break
            got[pat] = choice
            taken.add(choice[0])
        if len(got) == len(patterns):
            cost = sum(scarce(p_, pat.format(n=n)) for pat, (p_, _a) in got.items())
            if best is None or cost < best[0]:
                best = (cost, got)
            if cost == 0:
                break
    if best is not None:
        d.used_pins |= {p for p, _a in best[1].values()}
        return best[1]
    raise DesignError(f"{d.circ.parts[d.mcu].value}: no free pins provide {label} ({', '.join(patterns)})")


def mcu_connect(d: Design, net: str, pin: str, alternate: str) -> None:
    d.circ.connect(net, (d.mcu, pin))
    d.circ.parts[d.mcu].alternates[pin] = alternate


# ------------------------------------------------------------------------ recipes

def recipe_usb_c(d: Design, ref: str, entry: dict) -> None:
    """USB-C receptacle, sink only, USB 2.0: Rd 5.1k on CC1/CC2, ESD on D+/D-, shield RC."""
    blk = d.circ.parts[ref].block
    c = d.circ
    c.connect("VBUS", (ref, "VBUS"))
    c.connect("GND", (ref, "GND"))
    c.connect("USB_D+", (ref, "D+"))
    c.connect("USB_D-", (ref, "D-"))
    c.no_connect(ref, "SBU1", "SBU2")
    for cc in ("CC1", "CC2"):
        r = d.R(5.1e3, blk, net_a=f"USB_{cc}", net_b="GND")
        c.connect(f"USB_{cc}", (ref, cc))
    d.note(blk, "CC1/CC2: Rd = 5.1k to GND (sink, USB-C spec), separate per CC pin")
    sh = d.R(1e6, blk, net_a="USB_SHIELD", net_b="GND", tol="5%")
    d.C(4.7e-9, blk, "USB_SHIELD", "GND", voltage=100)
    c.connect("USB_SHIELD", (ref, "SHIELD"))
    d.note(blk, "Shield to GND through 1M || 4.7n (ESD path, no ground loop through the cable)")
    esd = c.add("U", "Power_Protection:USBLC6-2SC6", "USBLC6-2SC6", "Package_TO_SOT_SMD:SOT-23-6", blk,
                MPN="USBLC6-2SC6")
    c.connect("USB_D+", (esd, "I/O1"))
    c.connect("USB_D-", (esd, "I/O2"))
    c.connect("VBUS", (esd, "VBUS"))
    c.connect("GND", (esd, "GND"))
    d.note(blk, "USBLC6-2SC6 next to J1: D+/D- ESD clamp; route through its pads")
    d.rails.setdefault("VBUS", 5.0)
    d.interfaces.setdefault("USB2", {})["connector"] = ref


BUCKS = {
    # family prefix: datasheet application circuit (TPS6213x, SLVSAG7)
    "TPS6213": {"vfb": 0.8, "l": 2.2e-6, "cin": 10e-6, "cout": 22e-6, "css": 3.3e-9, "rpg": 100e3,
                "vin_max": 17, "pins": {"vin": "VIN", "sw": "SW", "vos": "VOS", "fb": "FB", "en": "EN",
                                        "pg": "PG", "ss": "SS/TR", "fsw": "FSW", "def": "DEF", "gnd": "GND"},
                "notes": ["FSW to GND: 2.5 MHz; DEF to GND: nominal output",
                          "SS/TR 3.3n: about 1 ms soft start", "L 2.2u, Isat >= 3 A, e.g. Coilcraft XAL4020-222"],
                "inductor_fp": "Inductor_SMD:L_Coilcraft_XAL4020-XXX"},
}


def recipe_buck(d: Design, ref: str, entry: dict) -> None:
    part = d.circ.parts[ref]
    blk = part.block
    fam = next((k for k in BUCKS if part.value.upper().startswith(k)), None)
    if fam is None:
        raise DesignError(f"{ref} {part.value}: no buck recipe yet (known: {', '.join(BUCKS)}); "
                          "add one to pcbai/design.py BUCKS from the datasheet's application circuit")
    k = BUCKS[fam]
    p = k["pins"]
    vin = entry.get("input", "VBUS")
    vout_net, vout = output_rail(d, entry)
    if d.rails.get(vin, 5.0) > k["vin_max"]:
        raise DesignError(f"{ref}: input {vin} above {k['vin_max']} V")
    c = d.circ
    c.connect(vin, (ref, p["vin"]), (ref, p["en"]))
    c.connect("GND", (ref, p["gnd"]), (ref, p["fsw"]), (ref, p["def"]))
    sw = f"SW_{ref}"
    c.connect(sw, (ref, p["sw"]))
    c.connect(vout_net, (ref, p["vos"]))
    lref = c.add("L", "Device:L", fmt(k["l"], "H"), k["inductor_fp"], blk, Current="3A")
    c.connect(sw, (lref, "1"))
    c.connect(vout_net, (lref, "2"))
    d.C(k["cin"], blk, vin, "GND", voltage=d.rating(vin))
    d.C(100e-9, blk, vin, "GND", voltage=d.rating(vin))
    d.C(k["cout"], blk, vout_net, "GND", voltage=d.rating(vout_net))
    # feedback divider: Vout = Vfb * (1 + Rtop / Rbot)
    rbot = 100e3
    rtop = e96(rbot * (vout / k["vfb"] - 1))
    real = k["vfb"] * (1 + rtop / rbot)
    fb = f"FB_{ref}"
    d.R(rtop, blk, net_a=vout_net, net_b=fb)
    d.R(rbot, blk, net_a=fb, net_b="GND")
    c.connect(fb, (ref, p["fb"]))
    ss = f"SS_{ref}"
    d.C(k["css"], blk, ss, "GND", voltage=d.rating(vout_net))
    c.connect(ss, (ref, p["ss"]))
    pg = f"PG_{ref}"
    d.R(k["rpg"], blk, net_a=pg, net_b=vout_net)
    c.connect(pg, (ref, p["pg"]))
    d.interfaces.setdefault("power_good", {})[pg] = ref
    d.note(blk, f"Vout = {k['vfb']} V x (1 + {fmt(rtop, 'R')}/{fmt(rbot, 'R')}) = {real:.3f} V "
                f"(target {vout} V, {100 * (real - vout) / vout:+.1f}%)")
    for n in k["notes"]:
        d.note(blk, n)


def output_rail(d: Design, entry: dict) -> tuple[str, float]:
    m = re.search(r"(\d+(?:\.\d+)?)\s*V", entry.get("role", ""))
    rails = d.spec.get("power", {}).get("rails", [])
    if entry.get("output"):
        r = next((r for r in rails if r["name"] == entry["output"]), None)
        if r:
            return r["name"], float(r["voltage"])
    if m:
        v = float(m.group(1))
        r = next((r for r in rails if abs(float(r["voltage"]) - v) < 0.05), None)
        if r:
            return r["name"], v
        return f"+{str(v).replace('.', 'V')}", v
    if rails:
        return rails[0]["name"], float(rails[0]["voltage"])
    raise DesignError(f"{entry.get('ref')}: output voltage unknown (say e.g. '3.3 V buck' or add power.rails)")


def recipe_ldo(d: Design, ref: str, entry: dict) -> None:
    blk = d.circ.parts[ref].block
    vin = entry.get("input", "VBUS")
    vout_net, _v = output_rail(d, entry)
    c = d.circ
    sym = c.lib().get(c.parts[ref].lib_id)
    names = {p.name for p in sym.pins}
    c.connect(vin, (ref, "VIN" if "VIN" in names else "IN"))
    c.connect(vout_net, (ref, "VOUT" if "VOUT" in names else "OUT"))
    c.connect("GND", (ref, "GND"))
    if "EN" in names:
        c.connect(vin, (ref, "EN"))
    for p in sym.pins:
        if p.name in ("NC", "DNC") and c.net_of(ref, p.number) is None:
            c.no_connect(ref, p.number)
    d.C(1e-6, blk, vin, "GND", voltage=d.rating(vin))
    d.C(1e-6, blk, vout_net, "GND", voltage=d.rating(vout_net))
    d.note(blk, "Input/output 1u ceramic as in the datasheet's typical application")


MCU_FAMILY = {
    # pins the KiCad symbol names only by their GPIO (shared pads)
    "STM32G0": {"reset_pin_name": "PF2", "notes": ["NRST shares PF2 (pin 10 on LQFP48): keep it as NRST in option bytes",
                                                   "BOOT0 shares PA14/SWCLK: boot selection via nBOOT_SEL option bit"]},
}


def recipe_mcu(d: Design, ref: str, entry: dict) -> None:
    d.mcu = ref
    blk = d.circ.parts[ref].block
    c = d.circ
    rail = entry.get("supply") or next(iter(n for n, v in d.rails.items() if 1.7 < v < 3.7), "+3V3")
    sym = c.lib().get(c.parts[ref].lib_id)
    fam = next((v for k, v in MCU_FAMILY.items() if c.parts[ref].value.upper().startswith(k)), {})
    n_vdd = 0
    for p in sym.pins:
        if GROUND_PIN.match(p.name):
            c.connect("GND", (ref, p.number))
        elif SUPPLY_PIN.match(p.name):
            c.connect(rail, (ref, p.number))
            d.used_pins.add(p.number)
            if p.name.upper().startswith("VREF"):
                d.C(100e-9, blk, rail, "GND", voltage=d.rating(rail))
                d.C(1e-6, blk, rail, "GND", voltage=d.rating(rail))
                d.note(blk, f"{p.name} (pin {p.number}): 100n + 1u at the pin")
            else:
                d.C(100e-9, blk, rail, "GND", voltage=d.rating(rail))
                n_vdd += 1
    d.C(4.7e-6, blk, rail, "GND", voltage=d.rating(rail))
    d.note(blk, f"{n_vdd} x 100n, one per supply pin, placed at the pin; 4.7u bulk")
    # dedicated pins of the larger STM32 (F2/F4/F7/H7): core regulator capacitors, boot and supply straps
    vcaps = [p for p in sym.pins if re.fullmatch(r"VCAP_?\d?", p.name, re.I)]
    for i, p in enumerate(vcaps, 1):
        net = f"VCAP{i}" if len(vcaps) > 1 else "VCAP"
        c.connect(net, (ref, p.number))
        d.used_pins.add(p.number)
        d.C(2.2e-6 if len(vcaps) > 1 else 4.7e-6, blk, net, "GND", voltage=6.3)
    if vcaps:
        d.note(blk, f"{', '.join(p.name for p in vcaps)}: {'2.2u' if len(vcaps) > 1 else '4.7u'} low-ESR "
                    "ceramic each to GND at the pin (internal core regulator, ESR < 1 ohm; ST AN4488)")
    for p in sym.pins:
        name = p.name.upper()
        if name == "BOOT0":
            c.connect("BOOT0", (ref, p.number))
            d.used_pins.add(p.number)
            d.R(10e3, blk, "BOOT0", "GND", tol="5%")
            d.note(blk, "BOOT0: 10k to GND (boot from flash; pull it high to enter the ROM bootloader)")
        elif name == "PDR_ON":
            c.connect(rail, (ref, p.number))
            d.used_pins.add(p.number)
            d.note(blk, "PDR_ON to VDD: internal power-on/power-down reset enabled")
        elif name == "BYPASS_REG":
            c.connect("GND", (ref, p.number))
            d.used_pins.add(p.number)
            d.note(blk, "BYPASS_REG to GND: internal core regulator on")
    reset = next((p for p in sym.pins if re.fullmatch(r"~?\{?N?RST\}?|~\{RESET\}|NRST", p.name)), None)
    if reset is None and fam.get("reset_pin_name"):
        reset = next(p for p in sym.pins if p.name == fam["reset_pin_name"])
    if reset is not None:
        c.connect("NRST", (ref, reset.number))
        d.used_pins.add(reset.number)
        d.C(100e-9, blk, "NRST", "GND", voltage=d.rating(rail))
        d.note(blk, "NRST: 100n to GND (reset filter)")
    for n in fam.get("notes", []):
        d.note(blk, n)
    d.rails.setdefault(rail, 3.3)
    d.interfaces.setdefault("mcu", {})["rail"] = rail


def recipe_i2c_device(d: Design, ref: str, entry: dict) -> None:
    blk = d.circ.parts[ref].block
    c = d.circ
    rail = entry.get("supply") or d.interfaces.get("mcu", {}).get("rail", "+3V3")
    sym = c.lib().get(c.parts[ref].lib_id)
    for p in sym.pins:
        name = re.sub(r"~\{([^}]*)\}", r"\1", p.name).upper()
        if GROUND_PIN.match(name):
            c.connect("GND", (ref, p.number))
        elif SUPPLY_PIN.match(name):
            c.connect(rail, (ref, p.number))
        elif name in ("SDA", "SDI/SDA", "SDA/SDI"):
            c.connect("I2C_SDA", (ref, p.number))
        elif name in ("SCL", "SCK/SCL", "SCL/SCK"):
            c.connect("I2C_SCL", (ref, p.number))
        elif re.fullmatch(r"A\d|ADDR|ADR|SA0|ADD\d", name):
            c.connect("GND", (ref, p.number))
            d.note(blk, f"{ref} {p.name} to GND (I2C address select)")
        elif name in ("WP", "WC"):
            c.connect("GND", (ref, p.number))
            d.note(blk, f"{ref} {p.name} to GND: memory writable (tie to VCC to protect it)")
        elif name in ("INT", "ALERT", "DRDY", "RDY", "INT1", "INT2", "IRQ"):
            c.no_connect(ref, p.number)
            d.note(blk, f"{ref} {p.name} not connected (wire it to an MCU pin via `connections:` if needed)")
        elif name in ("NC", "DNC"):
            c.no_connect(ref, p.number)
    d.C(100e-9, blk, rail, "GND", voltage=d.rating(rail))
    d.note(blk, f"{ref}: 100n at VDD")
    d.interfaces.setdefault("I2C", {}).setdefault("devices", []).append(ref)


# ------------------------------------------------------------------------ field buses
BUS_TERMINAL_FP = "TerminalBlock_Phoenix:TerminalBlock_Phoenix_PT-1,5-3-3.5-H_1x03_P3.50mm_Horizontal"
FIVE_VOLT_CAN = ("TJA10", "MCP25", "TCAN10", "MCP2542")   # bus side needs VCC 4.5-5.5 V


def _pin_name(name: str) -> str:
    return re.sub(r"~\{([^}]*)\}", r"\1", name).upper()


def _iface_opts(d: Design, kind: str) -> dict:
    return next((i for i in d.spec.get("interfaces", []) or []
                 if re.sub(r"[\s_-]", "", str(i.get("type", "")).upper()) == kind), {})


def bus_side(d: Design, blk: str, hi: str, lo: str, label: str, opts: dict, split: bool) -> None:
    """Connector, ESD clamp and termination of a differential field bus."""
    c = d.circ
    side = opts.get("edge", "bottom")
    j = c.add("J", "Connector_Generic:Conn_01x03", f"{label} bus", opts.get("connector_footprint", BUS_TERMINAL_FP), blk)
    c.connect(hi, (j, "1"))
    c.connect(lo, (j, "2"))
    c.connect("GND", (j, "3"))
    d.edge_parts[j] = side
    d.note(blk, f"{j}: {label} bus terminal (1 {hi}, 2 {lo}, 3 GND) on the {side} edge")
    esd = c.add("D", "Power_Protection:NUP2105L", "NUP2105L", "Package_TO_SOT_SMD:SOT-23", blk, MPN="NUP2105LT1G")
    c.connect(hi, (esd, "1"))
    c.connect(lo, (esd, "2"))
    c.connect("GND", (esd, "3"))
    d.note(blk, f"{esd} NUP2105L at the connector: bus ESD/surge clamp (24 V standoff covers the "
                "-7..+12 V common-mode range); route the pair through its pads")
    if not opts.get("termination", True):
        d.note(blk, f"no termination on this node (termination: false): only the two bus ends get 120R")
        return
    if split:
        mid = f"{label}_SPLIT"
        d.R(60.4, blk, net_a=hi, net_b=mid)
        d.R(60.4, blk, net_a=lo, net_b=mid)
        d.C(4.7e-9, blk, mid, "GND", voltage=50)
        d.note(blk, "split termination 2 x 60.4R + 4.7n to GND (120R differential, filters common-mode "
                    "noise); fit only at the two ends of the bus")
    else:
        d.R(120, blk, net_a=hi, net_b=lo)
        d.note(blk, "120R termination across the pair; fit only at the two ends of the bus")
    if opts.get("bias"):
        rail = d.interfaces.get("mcu", {}).get("rail", "+3V3")
        d.R(680, blk, net_a=hi, net_b=rail)
        d.R(680, blk, net_a=lo, net_b="GND")
        d.note(blk, "fail-safe bias 680R (A to supply, B to GND): one node per bus")


def recipe_can(d: Design, ref: str, entry: dict) -> None:
    """CAN transceiver: TXD/RXD to the MCU's FDCAN, CANH/CANL to the bus with ESD and termination."""
    blk = d.circ.parts[ref].block
    c = d.circ
    rail = entry.get("supply") or d.interfaces.get("mcu", {}).get("rail", "+3V3")
    five = c.parts[ref].value.upper().startswith(FIVE_VOLT_CAN)
    vcc_net = rail
    if five:
        vcc_net = next((n for n, v in d.rails.items() if abs(v - 5.0) < 0.3), None)
        if vcc_net is None:
            raise DesignError(f"{ref} {c.parts[ref].value}: needs a 5 V supply (none in the design); "
                              "use SN65HVD230 for 3.3 V only")
    sym = c.lib().get(c.parts[ref].lib_id)
    for p in sym.pins:
        name = _pin_name(p.name)
        if GROUND_PIN.match(name):
            c.connect("GND", (ref, p.number))
        elif name in ("VCC", "VDD"):
            c.connect(vcc_net, (ref, p.number))
            d.C(100e-9, blk, vcc_net, "GND", voltage=d.rating(vcc_net))
        elif name in ("VIO", "VLOGIC", "VIO/NC"):
            c.connect(rail, (ref, p.number))
            d.C(100e-9, blk, rail, "GND", voltage=d.rating(rail))
        elif name in ("TXD", "D", "TX"):
            c.connect("CAN_TX", (ref, p.number))
        elif name in ("RXD", "R", "RX"):
            c.connect("CAN_RX", (ref, p.number))
        elif name == "CANH":
            c.connect("CAN_H", (ref, p.number))
        elif name == "CANL":
            c.connect("CAN_L", (ref, p.number))
        elif name in ("S", "STB", "STBY", "RS", "SILENT"):
            c.connect("GND", (ref, p.number))
            d.note(blk, f"{ref} {p.name} to GND: normal (high-speed) mode; wire to a GPIO for standby")
        elif name in ("VREF", "SPLIT", "NC"):
            c.no_connect(ref, p.number)
    if d.mcu:
        try:
            pins = assign_pins(d, ["FDCAN{n}_TX", "FDCAN{n}_RX"], "CAN")
            mcu_connect(d, "CAN_TX", *pins["FDCAN{n}_TX"])
            mcu_connect(d, "CAN_RX", *pins["FDCAN{n}_RX"])
        except DesignError:
            pins = assign_pins(d, ["CAN{n}_TX", "CAN{n}_RX"], "CAN")
            mcu_connect(d, "CAN_TX", *pins["CAN{n}_TX"])
            mcu_connect(d, "CAN_RX", *pins["CAN{n}_RX"])
    d.note(blk, f"{ref}: VCC {vcc_net}" + (f", VIO {rail}" if five else "") + "; 100n at each supply pin")
    d.note(blk, "CAN_H/CAN_L: 120 ohm differential pair, coupled from the connector to the transceiver")
    bus_side(d, blk, "CAN_H", "CAN_L", "CAN", _iface_opts(d, "CAN"), split=True)
    d.interfaces.setdefault("CAN", {})["transceiver"] = ref


def recipe_rs485(d: Design, ref: str, entry: dict) -> None:
    """RS-485 transceiver: RO/DI to a USART, DE + /RE to its hardware driver-enable, A/B to the bus."""
    blk = d.circ.parts[ref].block
    c = d.circ
    rail = entry.get("supply") or d.interfaces.get("mcu", {}).get("rail", "+3V3")
    sym = c.lib().get(c.parts[ref].lib_id)
    for p in sym.pins:
        name = _pin_name(p.name)
        if GROUND_PIN.match(name):
            c.connect("GND", (ref, p.number))
        elif name in ("VCC", "VDD"):
            c.connect(rail, (ref, p.number))
            d.C(100e-9, blk, rail, "GND", voltage=d.rating(rail))
        elif name in ("RO", "R"):
            c.connect("RS485_RX", (ref, p.number))
        elif name in ("DI", "D"):
            c.connect("RS485_TX", (ref, p.number))
        elif name in ("DE", "RE", "/RE"):
            c.connect("RS485_DE", (ref, p.number))
        elif name in ("A", "Y"):
            c.connect("RS485_A", (ref, p.number))
        elif name in ("B", "Z"):
            c.connect("RS485_B", (ref, p.number))
        elif name == "NC":
            c.no_connect(ref, p.number)
    d.note(blk, f"{ref}: DE and /RE tied together (driver on = receiver off), driven by the USART's DE "
                "output (hardware direction control, no software timing)")
    if d.mcu:
        for inst in ("USART{n}", "LPUART{n}"):
            try:
                pins = assign_pins(d, [inst + "_TX", inst + "_RX", inst + "_DE"], "RS-485")
                break
            except DesignError:
                pins = None
        if pins is None:
            raise DesignError(f"{d.circ.parts[d.mcu].value}: no free USART with TX, RX and DE for RS-485")
        for net, key in (("RS485_TX", "_TX"), ("RS485_RX", "_RX"), ("RS485_DE", "_DE")):
            k = next(k for k in pins if k.endswith(key))
            mcu_connect(d, net, *pins[k])
        # the receiver output floats while /RE is high: a pull-up keeps the UART idle
        d.R(10e3, blk, net_a="RS485_RX", net_b=rail, tol="5%")
        d.R(10e3, blk, net_a="RS485_DE", net_b="GND", tol="5%")
        d.note(blk, "RO 10k pull-up (UART idles high while the receiver is off); DE 10k pull-down "
                    "(driver off during reset)")
    d.note(blk, "RS485_A/RS485_B: 120 ohm differential pair, coupled from the connector to the transceiver")
    bus_side(d, blk, "RS485_A", "RS485_B", "RS485", _iface_opts(d, "RS485"), split=False)
    d.interfaces.setdefault("RS485", {})["transceiver"] = ref


GPIO_AVOID = re.compile(r"^P(A1[1-4]|C1[45]|F[0-2])$")      # USB, SWD, 32k crystal, HSE, NRST


def free_gpio(d: Design, net: str) -> None:
    """Wire a net to a free plain GPIO of the MCU (not USB, SWD, oscillator or reset pins)."""
    sym = d.circ.lib().get(d.circ.parts[d.mcu].lib_id)
    for pin in sym.pins:
        name = pin.name.split("/")[0]
        if re.fullmatch(r"P[A-K]\d+", name) and not GPIO_AVOID.match(name) and pin.number not in d.used_pins \
                and d.circ.net_of(d.mcu, pin.number) is None:
            d.used_pins.add(pin.number)
            d.circ.connect(net, (d.mcu, pin.number))
            return
    raise DesignError(f"{d.circ.parts[d.mcu].value}: no free GPIO for {net}")


ETH_JACK = ("Connector:RJ45_Hanrun_HR911105A_Horizontal", "Connector_RJ:RJ45_Hanrun_HR911105A_Horizontal",
            "HR911105A")


ETH_BEAD = ("Inductor_SMD:L_0603_1608Metric", "BLM18PG121SN1D")     # 120R @ 100 MHz, 2 A
XTAL_STRAY_PF = 4.0             # board + pin capacitance assumed beside each crystal load capacitor
E12_PF = [10, 12, 15, 18, 22, 27, 33, 39, 47, 56, 68, 82]


def _load_caps(load_pf: float) -> float:
    """Each of the two crystal capacitors for a load capacitance: 2 * (CL - stray), nearest E12."""
    want = 2 * (load_pf - XTAL_STRAY_PF)
    return min(E12_PF, key=lambda v: abs(v - want)) * 1e-12


def _eth_crystal(d: Design, blk: str, xi: str, xo: str, cap: float | None = None, rf: float | None = None) -> str:
    """25 MHz crystal (3225, 30 ppm, 18 pF load); cap per side computed from the load unless given."""
    c = d.circ
    y = c.add("Y", "Device:Crystal_GND24", "25MHz", "Crystal:Crystal_SMD_3225-4Pin_3.2x2.5mm", blk,
              Frequency="25MHz", Tolerance="30ppm", Load="18pF")
    c.connect(xi, (y, "1"))
    c.connect(xo, (y, "3"))
    c.connect("GND", (y, "2"), (y, "4"))
    cap = cap or _load_caps(18.0)
    d.C(cap, blk, xi, "GND", voltage=50)
    d.C(cap, blk, xo, "GND", voltage=50)
    if rf:
        d.R(rf, blk, xi, xo, tol="5%")
    return y


def _eth_jack(d: Design, blk: str, rail: str, rx: tuple[str, str], tct: str, rct: str,
              leds: dict[str, str], led_res: list[tuple[float, str, str]], led_note: str) -> str:
    """HR911105A MagJack on a board edge: pairs, centre taps, LEDs (pins 9/10 green, 12/11 yellow;
    anode, cathode), shield 1nF/2kV to GND; nothing on the planes under it."""
    c = d.circ
    opts = _iface_opts(d, "ETHERNET") or _iface_opts(d, "ETH")
    lib_id, fp, mpn = ETH_JACK
    j = c.add("J", lib_id, "RJ45 MagJack", opts.get("connector_footprint", fp), blk, MPN=mpn)
    for pin, net in (("1", "ETH_TX_P"), ("2", "ETH_TX_N"), ("3", rx[0]), ("6", rx[1]), ("4", tct), ("5", rct),
                     ("8", "ETH_SHIELD"), ("SH", "ETH_SHIELD"), *leds.items()):
        c.connect(net, (j, pin))
    c.no_connect(j, "7")
    for val, na, nb in led_res:
        d.R(val, blk, na, nb, tol="5%")
    cap = d.C(1e-9, blk, "ETH_SHIELD", "GND")
    c.parts[cap].footprint = "Capacitor_SMD:C_1206_3216Metric"
    c.parts[cap].fields["Voltage"] = "2kV"
    c.flag_nets.add("ETH_SHIELD")
    side = opts.get("edge", "left")
    d.edge_parts[j] = side
    d.note(blk, f"{j} HR911105A MagJack on the {side} edge: transformer, 75R Bob-Smith network, 1000pF "
                f"and LEDs inside ({led_note})")
    d.no_plane_under.append(j)
    return j


def _eth_bead(d: Design, blk: str, rail: str, net: str, part: tuple[str, str] | None = None) -> str:
    fp, mpn = part or ETH_BEAD
    fb = d.circ.add("FB", "Device:FerriteBead_Small", "120R@100MHz", fp, blk, MPN=mpn)
    d.circ.connect(rail, (fb, "1"))
    d.circ.connect(net, (fb, "2"))
    return fb


def _eth_spi(d: Design, blk: str, rail: str, chip: str, pullups: tuple[str, ...], mode: str) -> None:
    if not d.mcu:
        return
    pins = assign_pins(d, ["SPI{n}_SCK", "SPI{n}_MISO", "SPI{n}_MOSI"], "Ethernet SPI")
    for net, key in (("ETH_SCK", "_SCK"), ("ETH_MISO", "_MISO"), ("ETH_MOSI", "_MOSI")):
        mcu_connect(d, net, *pins[next(k for k in pins if k.endswith(key))])
    for net in ("ETH_CS", "ETH_INT", "ETH_RST"):
        free_gpio(d, net)
    for net in pullups:
        d.R(10e3, blk, net, rail, tol="5%")
    d.note(blk, f"SPI to the MCU ({mode}); CS, INT and RESET on GPIOs; 10k pull-ups on "
                f"{', '.join(n.replace('ETH_', '') for n in pullups)} ({chip} stays deselected and out of "
                "reset while the MCU boots)")


def _eth_w5500(d: Design, ref: str, blk: str, rail: str) -> None:
    """WIZnet W5500 (SPI, MAC + PHY + TCP/IP), wired as WIZnet's reference schematic
    'W5500-Ref-RJ45WithMag' (2015-09-25)."""
    c = d.circ
    arail = rail + "A"
    d.rails.setdefault(arail, d.rails.get(rail, 3.3))
    fb = _eth_bead(d, blk, rail, arail, ("Inductor_SMD:L_0603_1608Metric", "HH-1M1608-121JT"))
    c.flag_nets.add(arail)              # supplied through the bead: a power flag for ERC
    sym = c.lib().get(c.parts[ref].lib_id)
    nets = {"TXP": "ETH_TX_P", "TXN": "ETH_TX_N", "RXP": "ETH_RX_P", "RXN": "ETH_RX_N", "EXRES1": "ETH_EXRES",
            "TOCAP": "ETH_TOCAP", "1V2O": "ETH_1V2O", "XI/CLKIN": "ETH_XI", "XO": "ETH_XO", "SCS": "ETH_CS",
            "SCLK": "ETH_SCK", "MISO": "ETH_MISO", "MOSI": "ETH_MOSI", "INT": "ETH_INT", "RST": "ETH_RST",
            "LINKLED": "ETH_LINK", "ACTLED": "ETH_ACT"}
    for p in sym.pins:
        name = _pin_name(p.name)
        if GROUND_PIN.match(name):
            c.connect("GND", (ref, p.number))
        elif name == "AVDD":
            c.connect(arail, (ref, p.number))
        elif name == "VDD":
            c.connect(rail, (ref, p.number))
        elif name in nets:
            c.connect(nets[name], (ref, p.number))
        elif name == "RSVD" and p.number != "23":      # RSVD 38..42 to ground, 23 open (reference)
            c.connect("GND", (ref, p.number))
        else:                        # VBG, RSVD 23, DNC, NC, SPDLED, DUPLED, PMODE (pull-ups: all capable)
            c.no_connect(ref, p.number)
    for _ in range(6):
        d.C(100e-9, blk, arail, "GND", voltage=d.rating(arail))
    d.C(10e-6, blk, arail, "GND", voltage=d.rating(arail))
    d.C(10e-6, blk, rail, "GND", voltage=d.rating(rail))
    d.C(100e-9, blk, rail, "GND", voltage=d.rating(rail))
    d.R(12.4e3, blk, "ETH_EXRES", "GND", tol="1%")
    d.C(4.7e-6, blk, "ETH_TOCAP", "GND", voltage=10)
    d.C(10e-9, blk, "ETH_1V2O", "GND", voltage=10)
    _eth_crystal(d, blk, "ETH_XI", "ETH_XO", cap=18e-12, rf=1e6)
    # line side: TX 49.9R to the analog rail, centre tap through 10R with 22n; RX 49.9R to a 10n
    # node, the RX lines isolated from the jack's centre tap by 6.8n (WIZnet's note for MagJacks)
    d.R(49.9, blk, "ETH_TX_P", arail)
    d.R(49.9, blk, "ETH_TX_N", arail)
    d.R(10, blk, arail, "ETH_CT")
    d.C(22e-9, blk, "ETH_CT", "GND", voltage=d.rating(arail))
    d.R(49.9, blk, "ETH_RX_P", "ETH_RXT")
    d.R(49.9, blk, "ETH_RX_N", "ETH_RXT")
    d.C(10e-9, blk, "ETH_RXT", "GND", voltage=d.rating(arail))
    d.C(6.8e-9, blk, "ETH_RX_P", "ETH_RD_P", voltage=50)
    d.C(6.8e-9, blk, "ETH_RX_N", "ETH_RD_N", voltage=50)
    _eth_jack(d, blk, rail, ("ETH_RD_P", "ETH_RD_N"), "ETH_CT", rail,
              {"9": rail, "10": "ETH_LINK_K", "12": rail, "11": "ETH_ACT_K"},
              [(330, "ETH_LINK_K", "ETH_LINK"), (330, "ETH_ACT_K", "ETH_ACT")],
              "green = link, yellow = activity, active low through 330R")
    d.note(blk, f"{fb}: ferrite bead from {rail} to {arail} (analog supply, as in WIZnet's reference); "
                "AVDD: 6 x 100n + 10u, VDD: 10u + 100n")
    d.note(blk, "EXRES1 12.4k 1%, TOCAP 4.7u, 1V2O 10n; 25 MHz crystal (<= 50 ppm) with 18p + 18p and 1M")
    d.note(blk, "ETH_TX/ETH_RX/ETH_RD: 100 ohm pairs, equal length; no planes under the jack and "
                "magnetics; shield to chassis, 1nF/2kV to GND")
    if d.mcu:
        _eth_spi(d, blk, rail, "W5500", ("ETH_RST", "ETH_INT", "ETH_CS"), "mode 0/3, up to 80 MHz")


def _eth_enc28j60(d: Design, ref: str, blk: str, rail: str) -> None:
    """Microchip ENC28J60 (SPI, 10BASE-T MAC + PHY), wired as datasheet DS39662E Figure 2-4 with
    silicon errata DS80349 (RBIAS for revisions B5/B7, a resistor across each LED)."""
    c = d.circ
    sym = c.lib().get(c.parts[ref].lib_id)
    nets = {"TPOUT+": "ETH_TX_P", "TPOUT-": "ETH_TX_N", "TPIN+": "ETH_RX_P", "TPIN-": "ETH_RX_N",
            "VCAP": "ETH_VCAP", "RBIAS": "ETH_RBIAS", "OSC1": "ETH_XI", "OSC2": "ETH_XO", "CS": "ETH_CS",
            "SCK": "ETH_SCK", "SO": "ETH_MISO", "SI": "ETH_MOSI", "INT": "ETH_INT", "RESET": "ETH_RST",
            "LEDA": "ETH_LEDA", "LEDB": "ETH_LEDB"}
    vdd = 0
    for p in sym.pins:
        name = _pin_name(p.name)
        if GROUND_PIN.match(name) or name.startswith("VSS"):       # VSS, VSSRX, VSSTX, VSSPLL, VSSOSC
            c.connect("GND", (ref, p.number))
        elif name.startswith("VDD"):                               # VDD, VDDTX, VDDRX, VDDPLL, VDDOSC
            c.connect(rail, (ref, p.number))
            vdd += 1
        elif name in nets:
            c.connect(nets[name], (ref, p.number))
        else:                                                      # CLKOUT, WOL, NC (reserved: open)
            c.no_connect(ref, p.number)
    for _ in range(vdd):
        d.C(100e-9, blk, rail, "GND", voltage=d.rating(rail))
    d.C(10e-6, blk, rail, "GND", voltage=d.rating(rail))
    d.C(10e-6, blk, "ETH_VCAP", "GND", voltage=10)
    d.R(2.32e3, blk, "ETH_RBIAS", "GND", tol="1%")
    cap = _load_caps(18.0)
    _eth_crystal(d, blk, "ETH_XI", "ETH_XO")
    # line side (Figure 2-4): TPOUT+/- 49.9R 1% to the TX centre tap, fed from the rail through a
    # ferrite bead (>= 80 mA) with 100n; TPIN+/- 49.9R 1% to a node with 100n, the RX centre tap on it
    fb = _eth_bead(d, blk, rail, "ETH_CT")
    d.C(100e-9, blk, "ETH_CT", "GND", voltage=d.rating(rail))
    d.R(49.9, blk, "ETH_TX_P", "ETH_CT")
    d.R(49.9, blk, "ETH_TX_N", "ETH_CT")
    d.R(49.9, blk, "ETH_RX_P", "ETH_RXT")
    d.R(49.9, blk, "ETH_RX_N", "ETH_RXT")
    d.C(100e-9, blk, "ETH_RXT", "GND", voltage=d.rating(rail))
    # LEDs sourced by the pins (the pin drives the anode): LEDB sourcing resets the PHY to half
    # duplex, which is what an auto-negotiating switch detects (the ENC28J60 cannot negotiate);
    # 10k across each LED makes the reset-time polarity detection reliable (errata 16)
    _eth_jack(d, blk, rail, ("ETH_RX_P", "ETH_RX_N"), "ETH_CT", "ETH_RXT",
              {"9": "ETH_LEDA_A", "10": "GND", "12": "ETH_LEDB_A", "11": "GND"},
              [(330, "ETH_LEDA", "ETH_LEDA_A"), (10e3, "ETH_LEDA_A", "GND"),
               (330, "ETH_LEDB", "ETH_LEDB_A"), (10e3, "ETH_LEDB_A", "GND")],
              "green = LEDA, link; yellow = LEDB, receive activity (PHLCON reset value); "
              "sourced through 330R, 10k across each LED")
    d.note(blk, f"VDD, VDDTX, VDDRX, VDDPLL, VDDOSC: 100n each at the pins + 10u; VCAP 10u low-ESR ceramic "
                "(internal 2.5 V regulator, no other load)")
    d.note(blk, f"RBIAS 2.32k 1% close to the chip, no signal traces beside it (silicon B5/B7; B1/B4 need "
                f"2.7k, errata 8); 25 MHz parallel-resonant crystal with {fmt(cap, 'C')} + {fmt(cap, 'C')}")
    d.note(blk, f"{fb}: ferrite bead to the TX centre tap (TPOUT sinks current continuously: rated >= 80 mA); "
                "TPOUT/TPIN 49.9R 1%; ETH_TX/ETH_RX 100 ohm pairs, short; no common-mode choke between "
                "TPOUT and the transformer")
    d.note(blk, "10BASE-T only, no duplex negotiation: LEDB wired for half duplex (PHCON1.PDPXMD = 0); "
                "set MACON3.FULDPX to match; up to 180 mA while transmitting")
    if d.mcu:
        _eth_spi(d, blk, rail, "ENC28J60", ("ETH_RST", "ETH_CS"),
                 "mode 0, 8..20 MHz; INT is a push-pull output, RESET and CS also have weak internal pull-ups")


RMII = [("ETH_REF_CLK", "ETH_REF_CLK"), ("ETH_MDIO", "ETH_MDIO"), ("ETH_MDC", "ETH_MDC"),
        ("ETH_CRS_DV", "ETH_CRS_DV"), ("ETH_RXD0", "ETH_RXD0"), ("ETH_RXD1", "ETH_RXD1"),
        ("ETH_TX_EN", "ETH_TX_EN"), ("ETH_TXD0", "ETH_TXD0"), ("ETH_TXD1", "ETH_TXD1")]


def _eth_lan8720(d: Design, ref: str, blk: str, rail: str) -> None:
    """Microchip (SMSC) LAN8720A RMII 10/100 PHY, wired as its datasheet (rev 1.4): internal 1.2 V
    regulator, REF_CLK Out mode (25 MHz crystal, 50 MHz REFCLKO to the MAC), Figure 3.18 line side."""
    c = d.circ
    if d.mcu and "ETH_REF_CLK" not in mcu_functions(d):
        raise DesignError(f"{ref} {c.parts[ref].value} is an RMII PHY and {c.parts[d.mcu].value} has no Ethernet "
                          "MAC; use an MCU with one (STM32F407/F429/F767/H7) or an SPI controller (W5500, "
                          "ENC28J60)")
    sym = c.lib().get(c.parts[ref].lib_id)
    nets = {"TXP": "ETH_TX_P", "TXN": "ETH_TX_N", "RXP": "ETH_RX_P", "RXN": "ETH_RX_N", "RBIAS": "ETH_RBIAS",
            "VDDCR": "ETH_VDDCR", "XTAL1/CLKIN": "ETH_XI", "XTAL2": "ETH_XO", "LED1/REGOFF": "ETH_LED1",
            "LED2/INTSEL": "ETH_LED2", "RXD0/MODE0": "ETH_RXD0", "RXD1/MODE1": "ETH_RXD1",
            "CRS_DV/MODE2": "ETH_CRS_DV", "MDIO": "ETH_MDIO", "MDC": "ETH_MDC", "INT/REFCLKO": "ETH_REFCLKO",
            "RST": "ETH_RST", "TXEN": "ETH_TX_EN", "TXD0": "ETH_TXD0", "TXD1": "ETH_TXD1"}
    sup = []
    for p in sym.pins:
        name = _pin_name(p.name)
        if GROUND_PIN.match(name):
            c.connect("GND", (ref, p.number))
        elif name in ("VDD1A", "VDD2A", "VDDIO"):
            c.connect(rail, (ref, p.number))
            sup.append(name)
        elif name in nets:
            c.connect(nets[name], (ref, p.number))
        else:                                       # RXER/PHYAD0: internal pull-down, PHY address 0
            c.no_connect(ref, p.number)
    for _ in sup:
        d.C(100e-9, blk, rail, "GND", voltage=d.rating(rail))
    d.C(1e-6, blk, rail, "GND", voltage=d.rating(rail))
    d.C(10e-6, blk, rail, "GND", voltage=d.rating(rail))
    d.C(1e-6, blk, "ETH_VDDCR", "GND", voltage=10)
    d.C(470e-12, blk, "ETH_VDDCR", "GND", voltage=50)
    d.circ.flag_nets.add("ETH_VDDCR")      # fed by the PHY's own 1.2 V regulator: a power flag for ERC
    d.R(12.1e3, blk, "ETH_RBIAS", "GND", tol="1%")
    cap = _load_caps(18.0)
    _eth_crystal(d, blk, "ETH_XI", "ETH_XO")
    d.R(10e3, blk, "ETH_LED2", "GND", tol="5%")          # nINTSEL = 0: REF_CLK Out, LED2 active high
    d.R(22, blk, "ETH_REFCLKO", "ETH_REF_CLK", tol="5%")  # source termination of the 50 MHz clock
    # line side (Figure 3.18): all four lines 49.9R to a node fed from the rail through a ferrite
    # bead; both transformer centre taps on that node, bypassed
    fb = _eth_bead(d, blk, rail, "ETH_CT")
    for n in ("ETH_TX_P", "ETH_TX_N", "ETH_RX_P", "ETH_RX_N"):
        d.R(49.9, blk, n, "ETH_CT")
    d.C(100e-9, blk, "ETH_CT", "GND", voltage=d.rating(rail))
    _eth_jack(d, blk, rail, ("ETH_RX_P", "ETH_RX_N"), "ETH_CT", "ETH_CT",
              {"9": "ETH_LED1_A", "10": "GND", "12": "ETH_LED2_A", "11": "GND"},
              [(270, "ETH_LED1", "ETH_LED1_A"), (270, "ETH_LED2", "ETH_LED2_A")],
              "green = LED1, link/activity; yellow = LED2, 100 Mbit/s; active high through 270R")
    d.R(1.5e3, blk, "ETH_MDIO", rail, tol="5%")          # MDIO is open drain (IEEE 802.3 22.2.4.5)
    d.note(blk, "VDD1A, VDD2A, VDDIO: 100n each at the pins + 1u + 10u; VDDCR (internal 1.2 V regulator, "
                "REGOFF = 0 by LED1's internal pull-down): 1u + 470p")
    d.note(blk, f"RBIAS 12.1k 1%; 25 MHz crystal with {fmt(cap, 'C')} + {fmt(cap, 'C')}; LED2/nINTSEL 10k to GND "
                "selects REF_CLK Out: REFCLKO (50 MHz) through 22R at the PHY to the MAC's REF_CLK")
    d.note(blk, f"{fb}: ferrite bead to the 49.9R terminations and transformer centre taps; ETH_TX/ETH_RX "
                "100 ohm pairs")
    d.note(blk, "RMII: REF_CLK, CRS_DV, RXD0/1, TX_EN, TXD0/1 short and on one layer over GND; MDIO 1.5k "
                "pull-up; MODE[2:0] straps (internal pull-ups, all capable with auto-negotiation) are read "
                "from the RXD/CRS_DV pins, so the MCU must leave them undriven during reset")
    d.interfaces.setdefault("ETH", {})["rmii"] = True
    # RMII samples TXD/RXD on REF_CLK edges (50 MHz, 20 ns): keep each direction's lines within a
    # few mm of each other (pcb-ai practice; the timing margin itself is nanoseconds)
    d.length_groups += [{"name": "RMII TX", "nets": ["ETH_TXD0", "ETH_TXD1", "ETH_TX_EN"], "tolerance_mm": 5.0},
                        {"name": "RMII RX", "nets": ["ETH_RXD0", "ETH_RXD1", "ETH_CRS_DV"], "tolerance_mm": 5.0}]
    if d.mcu:
        pins = assign_pins(d, [f for f, _n in RMII], "RMII")
        for f, net in RMII:
            mcu_connect(d, net, *pins[f])
        free_gpio(d, "ETH_RST")
        d.R(10e3, blk, "ETH_RST", rail, tol="5%")
        d.note(blk, "nRST on a GPIO with a 10k pull-up: hold low >= 100 us, release >= 25 ms after power-up "
                    "(a hardware reset after power-up is required)")


ETH_CHIPS = [(re.compile(r"^W5500", re.I), _eth_w5500), (re.compile(r"^ENC28J60", re.I), _eth_enc28j60),
             (re.compile(r"^LAN8720", re.I), _eth_lan8720)]


def recipe_ethernet(d: Design, ref: str, entry: dict) -> None:
    """Ethernet: the controller or PHY with its datasheet's reference circuit and an HR911105A MagJack."""
    c = d.circ
    value = c.parts[ref].value
    fn = next((f for pat, f in ETH_CHIPS if pat.match(value)), None)
    if fn is None:
        raise DesignError(f"{ref} {value}: the Ethernet recipe covers W5500, ENC28J60 (SPI) and LAN8720A "
                          "(RMII); for other chips connect the pins in 'connections:'")
    rail = entry.get("supply") or d.interfaces.get("mcu", {}).get("rail", "+3V3")
    fn(d, ref, c.parts[ref].block, rail)
    d.interfaces.setdefault("ETH", {})["controller"] = ref


# ------------------------------------------------------------------------ SDRAM (FMC)
# SDR SDRAM pins -> STM32 FMC functions; {b} is the SDRAM bank (SDCKE0/SDNE0 or SDCKE1/SDNE1)
SDRAM_FMC = [(re.compile(r"DQ(\d+)"), "FMC_D{0}"), (re.compile(r"A(\d+)"), "FMC_A{0}"),
             (re.compile(r"BA(\d)"), "FMC_BA{0}"), (re.compile(r"CLK"), "FMC_SDCLK"),
             (re.compile(r"CKE"), "FMC_SDCKE{b}"), (re.compile(r"CS"), "FMC_SDNE{b}"),
             (re.compile(r"RAS"), "FMC_SDNRAS"), (re.compile(r"CAS"), "FMC_SDNCAS"), (re.compile(r"WE"), "FMC_SDNWE"),
             (re.compile(r"LDQM|DQML|DQM0"), "FMC_NBL0"), (re.compile(r"UDQM|DQMH|DQM1"), "FMC_NBL1")]
# length matching to the clock: SDCLK is at most ~100 MHz (HCLK/2 on an F7/H7), a period of ~10 ns;
# 10 mm of FR-4 trace is ~70 ps (~6.7 ps/mm), under 1 % of it (pcb-ai practice, generous margin)
SDRAM_TOL_MM = 10.0


def recipe_sdram(d: Design, ref: str, entry: dict) -> None:
    """SDR SDRAM (IS42S16400J, W9812G6KH, MT48LC16M16A2, ...) on the MCU's FMC: every pin to its
    FMC function, 100n at each VDD/VDDQ pin + bulk, data and address/command length-matched to SDCLK."""
    c = d.circ
    blk = c.parts[ref].block
    rail = entry.get("supply") or d.interfaces.get("mcu", {}).get("rail", "+3V3")
    if not d.mcu:
        raise DesignError(f"{ref} {c.parts[ref].value}: an SDRAM needs an MCU with an FMC (STM32F4x9/F7/H7)")
    funcs = mcu_functions(d)
    if "FMC_SDCLK" not in funcs:
        raise DesignError(f"{ref} {c.parts[ref].value}: {c.parts[d.mcu].value} has no FMC SDRAM controller; use "
                          "an STM32F429/F469, F7 or H7 in a package with the FMC pins")
    sym = c.lib().get(c.parts[ref].lib_id)
    wiring, sup = [], 0
    for q in sym.pins:
        name = _pin_name(q.name).upper().lstrip("~")
        if name in ("GND", "GNDQ", "VSS", "VSSQ") or GROUND_PIN.match(name):
            c.connect("GND", (ref, q.number))
        elif name in ("VDD", "VDDQ") or SUPPLY_PIN.match(name):
            c.connect(rail, (ref, q.number))
            sup += 1
        elif name in ("NC", "DNU"):
            c.no_connect(ref, q.number)
        else:
            fn = next((tpl.format(*m.groups(), b="{b}") for rx, tpl in SDRAM_FMC if (m := rx.fullmatch(name))), None)
            if fn is None:
                raise DesignError(f"{ref} {c.parts[ref].value}: pin {q.name} has no FMC function")
            wiring.append((q.number, name, fn))
    bank = None
    for b in (0, 1):
        got = {}
        taken = set(d.used_pins)
        for _num, _name, fn in wiring:
            f = fn.format(b=b)
            opt = next(((p_, a) for p_, a in funcs.get(f, []) if p_ not in taken), None)
            if opt is None:
                break
            got[f] = opt
            taken.add(opt[0])
        if len(got) == len(wiring):
            bank = b
            break
    if bank is None:
        missing = sorted({fn.format(b=0) for _n, _nm, fn in wiring} - set(funcs))
        raise DesignError(f"{ref}: {c.parts[d.mcu].value} has no free pins for the SDRAM"
                          + (f" (missing {', '.join(missing[:6])})" if missing else ""))
    for num, name, fn in wiring:
        f = fn.format(b=bank)
        net = "SDRAM_" + f.removeprefix("FMC_").removeprefix("SD") if f.startswith("FMC_SD") else \
            "SDRAM_" + f.removeprefix("FMC_")
        c.connect(net, (ref, num))
        mcu_connect(d, net, *got[f])
        d.used_pins.add(got[f][0])
    for _ in range(sup):
        d.C(100e-9, blk, rail, "GND", voltage=d.rating(rail))
    d.C(10e-6, blk, rail, "GND", voltage=d.rating(rail))
    data = sorted({n for n in c.nets if re.fullmatch(r"SDRAM_(D\d+|NBL\d)", n)})
    cmd = sorted({n for n in c.nets if n.startswith("SDRAM_") and n not in data and n != "SDRAM_CLK"})
    d.length_groups += [{"name": "SDRAM data", "nets": data + ["SDRAM_CLK"], "tolerance_mm": SDRAM_TOL_MM},
                        {"name": "SDRAM address/command", "nets": cmd + ["SDRAM_CLK"], "tolerance_mm": SDRAM_TOL_MM}]
    d.note(blk, f"{ref} on FMC SDRAM bank {bank + 1} (SDCKE{bank}/SDNE{bank}): {len(wiring)} signals; 100n at each "
                f"of the {sup} VDD/VDDQ pins + 10u")
    d.note(blk, f"SDRAM data (D, NBL) and address/command lines length-matched to SDRAM_CLK within "
                f"{SDRAM_TOL_MM:g} mm; keep them on layers next to GND, SDRAM close to the MCU")
    d.interfaces.setdefault("SDRAM", {})[ref] = bank


def recipe_generic(d: Design, ref: str, entry: dict) -> None:
    blk = d.circ.parts[ref].block
    c = d.circ
    rail = entry.get("supply") or d.interfaces.get("mcu", {}).get("rail", "+3V3")
    sym = c.lib().get(c.parts[ref].lib_id)
    for p in sym.pins:
        if GROUND_PIN.match(p.name):
            c.connect("GND", (ref, p.number))
        elif SUPPLY_PIN.match(p.name):
            c.connect(rail, (ref, p.number))
            d.C(100e-9, blk, rail, "GND", voltage=d.rating(rail))
    d.warnings.append(f"{ref} {c.parts[ref].value}: no recipe for role {entry.get('role')!r}; only power pins "
                      "were connected, connect the rest in 'connections:'")


RECIPES = {"usb_c": recipe_usb_c, "buck": recipe_buck, "ldo": recipe_ldo, "mcu": recipe_mcu,
           "can": recipe_can, "rs485": recipe_rs485, "ethernet": recipe_ethernet, "i2c_device": recipe_i2c_device,
           "sdram": recipe_sdram, "generic": recipe_generic}
ORDER = ["usb_c", "buck", "ldo", "mcu", "can", "rs485", "ethernet", "sdram", "i2c_device", "generic"]


# ------------------------------------------------------------------------ interfaces

def iface_i2c(d: Design, spec: dict) -> None:
    if "I2C" not in d.interfaces:
        d.warnings.append("I2C interface requested but no I2C device in the parts list")
        return
    rail = d.interfaces["mcu"]["rail"]
    r = parse_value(f"{spec.get('pullups_kohm', 4.7)}k")
    blk = d.circ.parts[d.interfaces["I2C"]["devices"][0]].block
    d.R(r, blk, net_a="I2C_SCL", net_b=rail, tol="5%")
    d.R(r, blk, net_a="I2C_SDA", net_b=rail, tol="5%")
    d.note(blk, f"I2C pull-ups {fmt(r, 'R')} to {rail} (one pair per bus)")
    if d.mcu:
        pins = assign_pins(d, ["I2C{n}_SCL", "I2C{n}_SDA"], "I2C")
        (scl, scl_alt), (sda, sda_alt) = pins["I2C{n}_SCL"], pins["I2C{n}_SDA"]
        mcu_connect(d, "I2C_SCL", scl, scl_alt)
        mcu_connect(d, "I2C_SDA", sda, sda_alt)


def iface_usb2(d: Design, spec: dict) -> None:
    if not d.mcu:
        return
    pins = assign_pins(d, ["USB_DP", "USB_DM"], "USB")
    mcu_connect(d, "USB_D+", *pins["USB_DP"])
    mcu_connect(d, "USB_D-", *pins["USB_DM"])
    ohm = spec.get("diff_pair_ohm", 90)
    d.note(d.circ.parts[d.mcu].block, f"USB_D+/USB_D-: {ohm} ohm differential pair, length matched")


def iface_swd(d: Design, spec: dict) -> None:
    if not d.mcu:
        return
    c = d.circ
    conn = str(spec.get("connector", "")).lower()
    if "tc2030" in conn or "tag" in conn:
        lib_id, label = "Connector:Conn_ARM_SWD_TagConnect_TC2030", "Tag-Connect TC2030"
    else:
        lib_id, label = "Connector:Conn_ARM_JTAG_SWD_10", "ARM 10-pin SWD"
    blk = "swd"
    c.blocks.setdefault(blk, f"SWD debug ({label})")
    sym = c.lib().get(lib_id)
    fp = sym.props.get("Footprint") or "Connector_PinHeader_1.27mm:PinHeader_2x05_P1.27mm_Vertical_SMD"
    if "TC2030" in fp and not spec.get("legs", False):
        # the legged footprint's holes box the pads in; the no-legs pattern routes at 0.15 mm
        fp = fp.replace("IDC-FP", "IDC-NL")
        d.note(blk, "TC2030-IDC-NL footprint (cable held by a TC2030-CLIP); legs: true in the spec for IDC-FP")
    j = c.add("J", lib_id, label, fp, blk)
    pins = assign_pins(d, ["SYS_SWDIO", "SYS_SWCLK"], "SWD")
    mcu_connect(d, "SWDIO", *pins["SYS_SWDIO"])
    mcu_connect(d, "SWCLK", *pins["SYS_SWCLK"])
    rail = d.interfaces["mcu"]["rail"]
    for p in sym.pins:
        n = re.sub(r"~\{([^}]*)\}", r"\1", p.name).upper()
        if n in ("VCC", "VTREF", "VREF"):
            c.connect(rail, (j, p.number))
        elif GROUND_PIN.match(n) or n.startswith("GND"):
            c.connect("GND", (j, p.number))
        elif n in ("SWDIO", "SWDIO/TMS"):
            c.connect("SWDIO", (j, p.number))
        elif n in ("SWCLK", "SWCLK/TCK"):
            c.connect("SWCLK", (j, p.number))
        elif n in ("RESET", "NRST", "NRESET"):
            if "NRST" in c.nets:
                c.connect("NRST", (j, p.number))
            else:
                c.no_connect(j, p.number)
        else:
            c.no_connect(j, p.number)
    d.note(blk, "SWO not connected: Cortex-M0+ has no SWO" if "STM32G0" in c.parts[d.mcu].value.upper()
           else "SWO not used")


def iface_bus(d: Design, spec: dict) -> None:
    kind = re.sub(r"[\s_-]", "", str(spec.get("type", "")).upper())
    kind = {"ETHERNET": "ETH"}.get(kind, kind)
    if kind not in d.interfaces:
        d.warnings.append(f"{kind} interface requested but no {kind} transceiver in the parts list "
                          f"(add one, e.g. role '{kind} transceiver')")


INTERFACES = {"I2C": iface_i2c, "USB2": iface_usb2, "SWD": iface_swd, "CAN": iface_bus, "RS485": iface_bus,
              "ETHERNET": iface_bus, "ETH": iface_bus}


def mounting_holes(d: Design) -> None:
    mh = d.spec.get("board", {}).get("mounting_holes")
    if not mh:
        return
    dia = float(mh.get("diameter_mm", 3.2))
    size = {3.2: "M3", 2.7: "M2.5", 2.2: "M2", 4.3: "M4"}.get(dia)
    fp = f"MountingHole:MountingHole_{dia:g}mm_{size}" if size else f"MountingHole:MountingHole_{dia:g}mm"
    d.circ.blocks.setdefault("mech", "Mounting holes")
    for _ in range(int(mh.get("count", 4))):
        d.circ.add("H", "Mechanical:MountingHole", "MountingHole", fp, "mech")


FINE_PITCH = re.compile(r"QFN|QFP|DFN|BGA|_P0\.[3-6]\d*mm", re.I)
FIDUCIAL_FP = "Fiducial:Fiducial_1mm_Mask2mm"
TEST_POINT_FP = "TestPoint:TestPoint_Pad_D1.5mm"


def assembly_aids(d: Design) -> None:
    """Test points on every supply rail and ground (power-up checks, bring-up, production test),
    and three fiducials for pick-and-place when a fine-pitch part is on the board. Off with
    board.test_points: false / board.fiducials: false."""
    board = d.spec.get("board", {})
    circ = d.circ
    if board.get("test_points", True):
        rails = [n for n in circ.nets if n in d.rails or n in ("VBUS",)]
        gnd = "GND" if "GND" in circ.nets else None
        nets = sorted(set(rails), key=lambda n: -d.rails.get(n, 5.0)) + ([gnd] if gnd else [])
        if nets:
            circ.blocks.setdefault("test", "Test points")
        for net in nets:
            tp = circ.add("TP", "Connector:TestPoint", net, TEST_POINT_FP, "test")
            circ.connect(net, (tp, "1"))
    fine = any(FINE_PITCH.search(p.footprint or "") for p in circ.parts.values())
    if board.get("fiducials", fine):
        circ.blocks.setdefault("mech", "Mounting holes")
        for _ in range(3):
            circ.add("FID", "Mechanical:Fiducial", "Fiducial", FIDUCIAL_FP, "mech")


# ------------------------------------------------------------------------ builder

def load_spec(path: Path) -> dict:
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or "parts" not in spec:
        raise DesignError(f"{path}: a spec needs at least 'name' and 'parts'")
    return spec


def build_circuit(spec: dict, extra_libs: list[Path] | None = None) -> Design:
    circ = Circuit(spec.get("name", "design"))
    circ._lib = SymbolLibrary(extra=extra_libs)
    d = Design(spec, circ, passive=str(spec.get("constraints", {}).get("passive_size", "0402")))
    for r in spec.get("power", {}).get("rails", []):
        d.rails[r["name"]] = float(r["voltage"])
    if re.search(r"usb", str(spec.get("power", {}).get("input", "")), re.I):
        d.rails.setdefault("VBUS", 5.0)
    entries = []
    for e in spec["parts"]:
        lib_id, fp = resolve_part(d, e)
        recipe = e.get("recipe") or recipe_for(e.get("role", ""))
        if recipe == "usb_c" and not lib_id.startswith("Connector:USB_C"):
            lib_id = "Connector:USB_C_Receptacle_USB2.0_16P"  # generic receptacle symbol, part's own footprint
        if not lib_id:
            raise DesignError(f"{e.get('ref')} {e.get('mpn')}: no KiCad symbol found. Make one with "
                              f"'python -m pcbai part <datasheet.pdf> --name {e.get('mpn')}' and add "
                              "'symbol: pcbai:<name>' to the part, or give 'symbol: Library:Name'")
        if not fp and not circ.lib().get(lib_id).props.get("Footprint"):
            lsym = circ.lib().get(lib_id)
            pick = footprint_from_filters(lsym.props.get("ki_fp_filters", ""), e.get("mpn", ""),
                                          len({pn.number for pn in lsym.pins}))
            if pick:
                fp = pick[0]
                d.warnings.append(f"{e['ref']} {e.get('mpn')}: footprint {fp} ({pick[1]}); "
                                  "check it against the ordering code, or set `footprint:` in the spec")
        blk = recipe + "_" + e["ref"]
        title = {"usb_c": "USB-C input, ESD", "buck": f"{e.get('role', 'Buck')} ({e.get('mpn')})",
                 "ldo": f"{e.get('role', 'LDO')} ({e.get('mpn')})", "mcu": f"MCU ({e.get('mpn')})",
                 }.get(recipe, f"{e.get('role', 'Part')} ({e.get('mpn')})")
        circ.blocks[blk] = title[:1].upper() + title[1:]
        fields = {"MPN": e["mpn"]} if e.get("mpn") else {}
        if e.get("lcsc"):
            fields["LCSC"] = str(e["lcsc"])       # the assembler's stock number (JLCPCB)
        ref = circ.add(re.sub(r"\d+$", "", e["ref"]) or "U", lib_id, e.get("mpn") or lib_id.split(":")[1],
                       fp, blk, ref=e["ref"], **fields)
        entries.append((recipe, ref, e))
    for recipe in ORDER:
        for rname, ref, e in entries:
            if rname == recipe:
                RECIPES[recipe](d, ref, e)
    for itf in spec.get("interfaces", []):
        kind = re.sub(r"[\s_-]", "", str(itf.get("type", "")).upper())
        if kind not in INTERFACES:
            d.warnings.append(f"interface {kind}: not supported yet")
            continue
        INTERFACES[kind](d, itf)
    for con in spec.get("connections", []) or []:
        net, pins = con["net"], con["pins"]
        circ.connect(net, *[tuple(p.split(".", 1)) for p in pins])
    mounting_holes(d)
    assembly_aids(d)
    if d.mcu:  # unused MCU pins: no-connect flags
        sym = circ.lib().get(circ.parts[d.mcu].lib_id)
        for p in sym.pins:
            if circ.net_of(d.mcu, p.number) is None and (d.mcu, p.number) not in circ.no_connects:
                circ.no_connect(d.mcu, p.number)
    for blk, notes in d.block_notes.items():
        circ.block_notes[blk] = notes
    if "VBUS" in circ.nets:
        circ.flag_nets.add("VBUS")
    for part in circ.parts.values():  # footprint-only items (test pads, Tag-Connect) stay out of the BOM
        if part.footprint and "exclude_from_bom" in footprint_attrs(part.footprint):
            part.in_bom = False
    return d
