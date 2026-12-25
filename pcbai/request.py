"""Free-text design request -> design spec (YAML) for review.

    "4 layer 50x40 mm USB-C board with STM32G0B1CBT6, TPS62130 3.3 V 1 A buck, SHT40 humidity
     sensor on I2C, USB data, SWD over Tag-Connect, 4 M3 mounting holes"

Deterministic reading, the baseline for model B (phase 2b):

- part numbers are looked up in KiCad's installed symbol libraries; the library says what the
  part is (MCU_* -> MCU, Regulator_Switching -> buck, Sensor_* -> I2C sensor, ...);
- layers, size, thickness, rails (voltage, current), interfaces (USB data, I2C, SWD), holes,
  passive size and fab are read from the wording;
- what the request implies but does not name gets a default, said so in the notes (a USB-C
  receptacle, a regulator for a missing rail, 4.7k I2C pull-ups ...);
- anything it could not place is listed, never silently dropped.

The result is written for the user to read and edit before `python -m pcbai pcb`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pcbai.kicadlib import find_symbol
from pcbai.pcb import MAX_LAYERS, STACKUPS
from pcbai.thermal import estimate_rail_current, ldo_ok

DEFAULT_USB_C = "USB4105-GF-A"      # GCT, footprint in KiCad's library
DEFAULT_BUCK = "TPS62130"           # the buck with a recipe in design.py
DEFAULT_LDO = "AP2112K-3.3"         # 600 mA, SOT-23-5, VIN/EN/VOUT
DEFAULT_CAN = "SN65HVD230"          # 3.3 V CAN transceiver, up to 1 Mbit/s (classic CAN)
DEFAULT_CAN_FD = "TJA1051T-3"       # CAN FD up to 5 Mbit/s, needs 5 V + VIO
DEFAULT_RS485 = "MAX3485"           # 3.3 V RS-485, 10 Mbit/s
DEFAULT_ETH = "W5500"               # SPI Ethernet controller: MAC + 10/100 PHY + TCP/IP, 3.3 V
DEFAULT_RMII_PHY = "LAN8720A"       # RMII 10/100 PHY for an MCU with an Ethernet MAC
# bare names without a package, as people write them -> an orderable part with a KiCad symbol
ALIASES = {"ENC28J60": "ENC28J60-I/SO", "LAN8720": "LAN8720A", "LAN8720AI": "LAN8720AI-CP"}
ETH_PHY_SYM = re.compile(r"LAN87|KSZ80|DP838", re.I)
LDO_FOOTPRINT = "Package_TO_SOT_SMD:SOT-23-5"
NOT_PARTS = {"USB2", "USB3", "I2C", "I3C", "SPI", "UART", "SWD", "JTAG", "M2", "M3", "M4", "M25", "IPC2221",
             "FR4", "ENIG", "HASL", "RS485", "RS232", "CAN", "LIN", "0402", "0603", "0805", "1206", "JLCPCB",
             "QFN", "TSSOP", "SOIC", "LQFP", "BGA", "IEC61000", "ESD", "TC2030", "USBC", "3V3", "5V0", "1V8"}
# part-number-like: upper-case letters and digits mixed (STM32G0B1CBT6, 24LC256, SHT40-AD1B, AP2112K-3.3)
MPN_RE = re.compile(r"(?<![\w.-])((?=[A-Z0-9]*[A-Z])(?=[A-Z0-9]*\d)[A-Z0-9]+(?:[-/][A-Z0-9.]*[A-Z0-9])*)(?![\w-])")


@dataclass
class Request:
    text: str
    spec: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)       # defaults chosen, assumptions
    unknown: list[str] = field(default_factory=list)     # could not be placed: user must act


def _num(s: str) -> float:
    return float(s.replace(",", "."))


def _slug(text: str) -> str:
    words = re.findall(r"[a-z0-9]+", text.lower())
    stop = {"a", "an", "the", "with", "and", "board", "pcb", "layer", "layers", "mm", "on", "for", "of", "to", "x"}
    keep = [w for w in words if w not in stop and not w.isdigit()][:4]
    return "_".join(keep) or "design"


def role_for(lib: str, sym: str, text: str, mpn: str) -> tuple[str, str | None]:
    """(role, rail voltage hint) for a KiCad library symbol."""
    near = _near(text, mpn)
    volt = re.search(r"(\d+(?:[.,]\d+)?)\s*V(?![A-Za-z])", near)
    v = f"{_num(volt.group(1)):g} V " if volt else ""
    if lib.startswith("MCU_"):
        return "MCU", None
    if lib == "Regulator_Switching":
        return f"{v}buck".strip(), v.strip() or None
    if lib == "Regulator_Linear":
        return f"{v}LDO".strip(), v.strip() or None
    if lib.startswith("Sensor_"):
        kind = lib.split("_", 1)[1].lower()
        return f"{kind} sensor", None
    if lib == "Memory_EEPROM":
        return "I2C EEPROM", None
    if lib.startswith("Connector") and "USB" in sym.upper():
        return "USB-C receptacle", None
    if lib == "Interface_CAN_LIN" and not re.search(r"LIN|MCP25625|MCP251", sym.upper()):
        return "CAN transceiver", None
    if lib == "Interface_UART" and re.search(r"485|THVD14|ISL3|SP348|ADM348|LTC285", sym.upper()):
        return "RS-485 transceiver", None
    if lib == "Interface_Ethernet":
        return ("Ethernet PHY" if ETH_PHY_SYM.search(sym) else "Ethernet controller"), None
    return lib.replace("_", " "), None


def _near(text: str, token: str, span: int = 60) -> str:
    i = text.upper().find(token.upper())
    if i < 0:
        return ""
    end = text.find(",", i + len(token))
    end = len(text) if end < 0 else min(end, i + len(token) + span)
    return text[i:end]


def parse_request(text: str, name: str | None = None) -> Request:
    req = Request(text=" ".join(text.split()))
    t = req.text
    low = t.lower()

    # ---------------------------------------------------------------- board
    board: dict = {}
    m = re.search(r"(\d+)\s*-?\s*(?:layers?|l\b)", low)
    board["layers"] = int(m.group(1)) if m else 2
    if not m:
        req.notes.append("layers not given: 2")
    elif board["layers"] not in STACKUPS:
        n = board["layers"]
        board["layers"] = min((k for k in STACKUPS if k >= n), default=MAX_LAYERS)
        req.notes.append(f"{n} layers is not a supported stack-up (even counts 2-{MAX_LAYERS}): "
                         f"using {board['layers']}")
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:mm)?\s*[x×*]\s*(\d+(?:[.,]\d+)?)\s*mm", low)
    if m:
        board["size_mm"] = [_num(m.group(1)), _num(m.group(2))]
    else:
        board["size_mm"] = [50, 40]
        req.notes.append("board size not given: 50 x 40 mm (say e.g. '60x40 mm')")
    m = re.search(r"(\d(?:[.,]\d+)?)\s*mm\s*thick|thickness\s*(\d(?:[.,]\d+)?)", low)
    board["thickness_mm"] = _num(m.group(1) or m.group(2)) if m else 1.6
    if board["layers"] >= 4:
        board["stackup"] = "-".join(STACKUPS[board["layers"]])
    m = re.search(r"(\d+)?\s*(?:x\s*)?(m2(?:\.5)?|m3|m4)?\s*(?:mounting )?holes?", low)
    if m and ("hole" in low):
        size = (m.group(2) or "m3").upper()
        dia = {"M2": 2.2, "M2.5": 2.7, "M3": 3.2, "M4": 4.3}[size]
        board["mounting_holes"] = {"count": int(m.group(1) or 4), "diameter_mm": dia,
                                   "inset_mm": round(dia / 2 + 1.9, 1)}
    spec: dict = {"name": name or _slug(t), "description": t, "board": board}
    spec["fab"] = {2: "jlcpcb_2layer", 4: "jlcpcb_4layer"}.get(board["layers"], "jlcpcb_multilayer")
    if "jlc" not in low:
        req.notes.append(f"design rules: {spec['fab']} (common low-cost fab limits)")

    # ---------------------------------------------------------------- parts by part number
    parts: list[dict] = []
    rails: dict[str, dict] = {}
    n = {"U": 0, "J": 0}

    def add(ref_kind: str, mpn: str, role: str) -> dict:
        n[ref_kind] += 1
        e = {"ref": f"{ref_kind}{n[ref_kind]}", "mpn": mpn, "role": role}
        parts.append(e)
        return e

    seen: set[str] = set()
    for tok in MPN_RE.findall(t):
        key = tok.upper()
        if key in seen or key in NOT_PARTS or re.fullmatch(r"\d+(\.\d+)?[A-Z]{0,3}", key) \
                or re.fullmatch(r"[A-Z]{1,2}\d{1,2}", key) or len(key) < 4:
            continue
        seen.add(key)
        if key in ALIASES:
            req.notes.append(f"{tok} taken as {ALIASES[key]}; give the full part number for another package")
            tok = ALIASES[key]
        hits = find_symbol(tok)
        if not hits:
            req.unknown.append(f"{tok}: not in KiCad's libraries; make it first with "
                               f"`python -m pcbai part <datasheet.pdf> --name {tok}`, then add `symbol: pcbai:{tok}`")
            continue
        lib, sym = hits[0][1].split(":", 1)
        role, volt = role_for(lib, sym, t, tok)
        kind = "J" if lib.startswith("Connector") else "U"
        add(kind, tok, role)
        if volt:
            rails.setdefault(volt, {})

    # ---------------------------------------------------------------- what the words imply
    has = lambda pat: re.search(pat, low) is not None  # noqa: E731
    roles = " ".join(p["role"].lower() for p in parts)
    if has(r"usb.?c") and "usb-c" not in roles:
        e = add("J", DEFAULT_USB_C, "USB-C receptacle")
        req.notes.append(f"{e['ref']}: USB-C receptacle {DEFAULT_USB_C} (GCT, 16-pin, KiCad footprint)")
    roles = " ".join(p["role"].lower() for p in parts)
    if has(r"\bcan\b|can.?fd|can.?bus") and "can transceiver" not in roles:
        fd = has(r"can.?fd")
        five = has(r"usb|5\s*v")
        mpn = DEFAULT_CAN_FD if fd and five else DEFAULT_CAN
        e = add("U", mpn, "CAN transceiver")
        req.notes.append(f"{e['ref']}: CAN transceiver {mpn} ("
                         + ("CAN FD, 5 V bus side from VBUS" if mpn == DEFAULT_CAN_FD else
                            "3.3 V, classic CAN up to 1 Mbit/s; say 'CAN FD' with a 5 V supply for TJA1051T-3")
                         + "), bus terminal, ESD clamp and split 120R termination")
    if has(r"rs.?485|rs.?422") and "rs-485 transceiver" not in roles:
        e = add("U", DEFAULT_RS485, "RS-485 transceiver")
        req.notes.append(f"{e['ref']}: RS-485 transceiver {DEFAULT_RS485} (3.3 V, 10 Mbit/s, DE from the USART), "
                         "bus terminal, ESD clamp and 120R termination")
    if has(r"\brmii\b") and "ethernet" not in roles:
        e = add("U", DEFAULT_RMII_PHY, "Ethernet PHY")
        req.notes.append(f"{e['ref']}: RMII PHY {DEFAULT_RMII_PHY} (10/100, auto-MDIX) to the MCU's Ethernet MAC, "
                         "25 MHz crystal with the 50 MHz REF_CLK from the PHY, HR911105A MagJack")
        roles = " ".join(p["role"].lower() for p in parts)
    if has(r"ethernet|\brj.?45\b|\blan\b|10/100") and "ethernet" not in roles:
        e = add("U", DEFAULT_ETH, "Ethernet controller")
        req.notes.append(f"{e['ref']}: Ethernet {DEFAULT_ETH} over SPI (10/100, hardware TCP/IP) with an HR911105A "
                         "MagJack (transformer and LEDs inside), WIZnet reference circuit")


    # rails: "3.3 V", "3V3", "1 A"
    for m in re.finditer(r"(\d+(?:[.,]\d+)?)\s*v(?![a-z])|(\d)v(\d)", low):
        v = _num(m.group(1)) if m.group(1) else float(f"{m.group(2)}.{m.group(3)}")
        ctx = low[max(0, m.start() - 25): m.end() + 25]
        if 0.8 <= v <= 12 and not re.search(r"usb|input|vin|battery|from", ctx) and v != 5:
            rails.setdefault(f"{v:g} V", {})
    rail_list = []
    for vtxt in rails:
        v = float(vtxt.split()[0])
        name_ = f"+{vtxt.split()[0].replace('.', 'V')}" if "." in vtxt else f"+{vtxt.split()[0]}V"
        cur = re.search(re.escape(vtxt.split()[0]) + r"\s*v[^,;]*?(\d+(?:[.,]\d+)?)\s*(m?a)\b", low)
        amps = (_num(cur.group(1)) / (1000 if cur.group(2) == "ma" else 1)) if cur else None
        rail_list.append({"name": name_, "voltage": v, **({"current_a": amps} if amps else {})})
    if not rail_list and any(p["role"] == "MCU" for p in parts):
        rail_list.append({"name": "+3V3", "voltage": 3.3})
        req.notes.append("no rail given: +3V3 for the MCU")
    input_desc = "USB-C 5 V, sink only" if any("usb-c" in p["role"].lower() for p in parts) else None
    power: dict = {}
    if input_desc:
        power["input"] = input_desc
    if rail_list:
        power["rails"] = rail_list
    # a regulator for each rail that has none
    for r in rail_list:
        if any(re.search(rf"{r['voltage']:g} v (buck|ldo)", p["role"].lower()) for p in parts):
            continue
        reg = next((p for p in parts if p["role"] in ("buck", "LDO")), None)
        if reg:
            reg["role"] = f"{r['voltage']:g} V {reg['role']}"
            continue
        if input_desc and r["voltage"] < 5:
            amps = r.get("current_a") or estimate_rail_current({"parts": parts})
            how = f"{amps:g} A" if r.get("current_a") else f"~{amps:g} A estimated from the loads"
            # an LDO only where it stays cool: its loss (Vin - Vout) x I heats a small package fast
            if r["voltage"] == 3.3 and amps <= 0.6 and ldo_ok(5.0, 3.3, amps, LDO_FOOTPRINT, board["layers"]):
                e = add("U", DEFAULT_LDO, f"{r['voltage']:g} V LDO")
                why = "LDO: cool enough at this current"
            else:
                e = add("U", DEFAULT_BUCK, f"{r['voltage']:g} V buck")
                why = "buck: an LDO would run too hot" if r["voltage"] == 3.3 and amps <= 0.6 else "buck"
            req.notes.append(f"{e['ref']}: no regulator named for {r['name']}; chose {e['mpn']} ({why}, {how})")
    spec["power"] = power
    spec["parts"] = parts

    ifaces = []
    if any("usb-c" in p["role"].lower() for p in parts) and has(r"usb\s*(2|data|device|cdc|dfu|full.?speed|comm)|data over usb"):
        ifaces.append({"type": "USB2", "diff_pair_ohm": 90})
    elif any("usb-c" in p["role"].lower() for p in parts):
        req.notes.append("USB-C used for power only; say 'USB data' to wire D+/D- to the MCU")
    if has(r"\bi2c\b") or any("sensor" in p["role"] or "EEPROM" in p["role"] for p in parts):
        m = re.search(r"(\d+(?:[.,]\d+)?)\s*k\w*\s*pull", low)
        ifaces.append({"type": "I2C", "pullups_kohm": _num(m.group(1)) if m else 4.7})
    if has(r"\bswd\b|tag.?connect|debug"):
        conn = "Tag-Connect TC2030" if has(r"tag.?connect|tc2030") else "10-pin 1.27 mm"
        ifaces.append({"type": "SWD", "connector": conn})
    elif any(p["role"] == "MCU" for p in parts):
        req.notes.append("no debug header asked for; say 'SWD' (or 'Tag-Connect') to add one")
    if any(p["role"] == "CAN transceiver" for p in parts):
        ifaces.append({"type": "CAN", "termination": not has(r"no termination|without termination"),
                       "edge": "bottom"})
    if any(p["role"] == "RS-485 transceiver" for p in parts):
        ifaces.append({"type": "RS485", "termination": not has(r"no termination|without termination"),
                       "edge": "right" if any(p["role"] == "CAN transceiver" for p in parts) else "bottom"})
    if any(p["role"] in ("Ethernet controller", "Ethernet PHY") for p in parts):
        used = {i.get("edge") for i in ifaces}
        ifaces.append({"type": "ETHERNET", "edge": next(e for e in ("left", "right", "bottom") if e not in used)})
    spec["interfaces"] = ifaces

    cons: dict = {}
    m = re.search(r"\b(0201|0402|0603|0805)\b", t)
    cons["passive_size"] = m.group(1) if m else ("0402" if board["layers"] >= 4 else "0603")
    cons["keep_out_mm"] = 1.0
    edge = [p["ref"] for p in parts if p["ref"].startswith("J") and "usb" in p["role"].lower()]
    if edge:
        cons["connectors_on_edge"] = edge
    spec["constraints"] = cons

    if not parts:
        req.unknown.append("no parts recognised: name them by part number (e.g. STM32G0B1CBT6, SHT40-AD1B)")
    for p in parts:
        from pcbai.design import recipe_for
        if p["role"] != "USB-C receptacle" and recipe_for(p["role"]) == "generic":
            req.notes.append(f"{p['ref']} {p['mpn']}: role '{p['role']}' has no recipe; only its power pins will "
                             "be wired, add `connections:` for the rest")
    # nothing part-number-like may vanish: each token is a part, a known non-part, or reported
    used = {p["mpn"].upper() for p in parts} | {u.split(":")[0].upper() for u in req.unknown}
    used |= {k for k, v in ALIASES.items() if v.upper() in used}
    for tok in MPN_RE.findall(t):
        k = tok.upper()
        if k not in used and k not in NOT_PARTS and not re.fullmatch(r"\d+(\.\d+)?[A-Z]{0,3}|[A-Z]{1,2}\d{1,2}", k) \
                and len(k) >= 4:
            req.unknown.append(f"{tok}: looks like a part number but was not used; check the spelling")
    req.spec = spec
    return req


def to_yaml(req: Request) -> str:
    import yaml

    head = ["# Drafted by `python -m pcbai spec` from:", *(f"#   {line}" for line in _wrap(req.text)), "#"]
    head += [f"# NOTE: {n}" for n in req.notes]
    head += [f"# TODO: {u}" for u in req.unknown]
    head.append("# Review and edit, then: python -m pcbai pcb <this file>")
    body = yaml.safe_dump(req.spec, sort_keys=False, allow_unicode=True, width=100, default_flow_style=None)
    return "\n".join(head) + "\n\n" + body


def _wrap(text: str, width: int = 90) -> list[str]:
    import textwrap
    return textwrap.wrap(text, width) or [""]
