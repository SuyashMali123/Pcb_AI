"""Thermal check of the regulators: power loss -> junction temperature.

Estimates only, the way an engineer does them on paper before a thermal simulation:

- loss: LDO (Vin - Vout) x I; buck Pout x (1/efficiency - 1), most of it in the IC;
- junction temperature Tj = Ta + P x theta_JA, theta_JA a typical value for the package on a
  4-layer JEDEC board with planes, x1.4 on 2 layers (less copper to spread the heat);
- the rail current from the spec, or estimated from the loads on the rail (and marked so).

Tj above 100 C is a warning (less than 25 C margin to the usual 125 C limit), above 125 C an
error. Replace theta_JA with the datasheet's value when it matters.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# typical theta_JA (C/W), 4-layer board; first match wins
THETA_JA = [
    (r"ThermalVias|PowerPAD|HTSSOP|-EP|_EP|1EP", 45.0),       # exposed pad soldered, with vias
    (r"TO-263|D2PAK", 40.0),
    (r"TO-252|DPAK", 50.0),
    (r"SOT-223", 60.0),
    (r"SOT-89", 110.0),
    (r"QFN|DFN|SON", 60.0),
    (r"LQFP|TQFP|QFP", 60.0),
    (r"TSSOP", 110.0),
    (r"SOIC|SO-", 120.0),
    (r"MSOP|VSSOP", 180.0),
    (r"SOT-23-[56]|TSOT", 200.0),
    (r"SOT-23|SOT-323|SC-70", 250.0),
]
TWO_LAYER_FACTOR = 1.4
TJ_WARN, TJ_MAX = 100.0, 125.0
BUCK_EFFICIENCY = 0.88          # at the rail current, typical for a 5 V -> 3.3 V synchronous buck
BUCK_IC_SHARE = 0.7             # the rest is lost in the inductor and capacitors
# typical supply current per load (A) when the spec gives none
LOAD_CURRENT = [(r"^MCU", 0.05), (r"CAN transceiver", 0.07), (r"RS-?485", 0.06),   # bus driven, terminated
                (r"ENC28J60", 0.19),                         # 180 mA max transmitting, plus the LEDs
                (r"LAN8720", 0.065),                         # 54 mA max at 100BASE-TX, plus the LEDs
                (r"Ethernet", 0.15),                         # W5500: 132 mA at 100BASE-TX, plus the LEDs
                (r"sensor", 0.005), (r"EEPROM|flash|memory", 0.005), (r"LED", 0.01)]
LOAD_DEFAULT = 0.01
ESTIMATE_MARGIN = 1.5


def theta_ja(footprint: str, layers: int) -> float:
    name = footprint.split(":")[-1]
    val = next((v for pat, v in THETA_JA if re.search(pat, name, re.I)), 150.0)
    return val * (TWO_LAYER_FACTOR if layers <= 2 else 1.0)


def junction_temp(p_w: float, footprint: str, layers: int, ambient: float = 40.0) -> float:
    return ambient + p_w * theta_ja(footprint, layers)


@dataclass
class RegulatorHeat:
    ref: str
    value: str
    kind: str              # "buck" or "LDO"
    footprint: str
    vin: float
    vout: float
    current_a: float
    current_estimated: bool
    loss_w: float
    theta_ja: float
    tj_c: float
    verdict: str           # ok / warning / error

    def line(self) -> str:
        cur = f"{self.current_a:.2f} A" + (" (estimated)" if self.current_estimated else "")
        return (f"{self.ref} {self.value} ({self.kind}, {self.footprint.split(':')[-1]}): "
                f"{self.vin:g} -> {self.vout:g} V at {cur}, loss {self.loss_w:.2f} W, "
                f"theta_JA ~{self.theta_ja:.0f} C/W, Tj ~{self.tj_c:.0f} C: {self.verdict}")


def estimate_rail_current(spec: dict) -> float:
    total = 0.0
    for p in spec.get("parts", []) or []:
        role = p.get("role", "")
        if re.search(r"buck|LDO|regulator|connector|receptacle|header", role, re.I) and \
                not re.search(r"transceiver", role, re.I):
            continue
        what = f"{role} {p.get('mpn', '')}"
        total += next((a for pat, a in LOAD_CURRENT if re.search(pat, what, re.I)), LOAD_DEFAULT)
    return round(total * ESTIMATE_MARGIN, 3)


def regulator_heat(d, layers: int, ambient: float = 40.0) -> list[RegulatorHeat]:
    """One entry per regulator of a built Design."""
    from pcbai.design import output_rail
    spec = d.spec
    rails = {r["name"]: r for r in spec.get("power", {}).get("rails", []) or []}
    out = []
    for entry in spec.get("parts", []) or []:
        ref = entry.get("ref")
        part = d.circ.parts.get(ref)
        if part is None or not part.block.startswith(("buck_", "ldo_")):
            continue
        kind = "buck" if part.block.startswith("buck_") else "LDO"
        vout_net, vout = output_rail(d, entry)
        vin = d.rails.get(entry.get("input", "VBUS"), 5.0)
        r = rails.get(vout_net, {})
        if r.get("current_a"):
            cur, est = float(r["current_a"]), False
        else:
            cur, est = estimate_rail_current(spec), True
        if kind == "LDO":
            loss = max(0.0, vin - vout) * cur
        else:
            loss = vout * cur * (1 / BUCK_EFFICIENCY - 1) * BUCK_IC_SHARE
        th = theta_ja(part.footprint, layers)
        tj = ambient + loss * th
        verdict = "error" if tj > TJ_MAX else "warning" if tj > TJ_WARN else "ok"
        out.append(RegulatorHeat(ref, part.value, kind, part.footprint, vin, vout, cur, est,
                                 round(loss, 3), th, round(tj, 1), verdict))
    return out


def ldo_ok(vin: float, vout: float, amps: float, footprint: str, layers: int, ambient: float = 40.0) -> bool:
    """Would an LDO in this package stay below the warning temperature?"""
    return junction_temp(max(0.0, vin - vout) * amps, footprint, layers, ambient) <= TJ_WARN
