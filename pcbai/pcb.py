"""Design -> placed, routed and checked KiCad board, plus fabrication outputs.

Steps (each one checked):
  1. plan: parts, footprints, nets, board size/layers, design rules from the fab profile;
  2. KiCad (its own Python, pcbnew): footprints, nets, placement, outline, planes, DSN export;
  3. Freerouting (Java, headless) routes the DSN -> SES;
  4. KiCad: SES import, zone fill, silkscreen tidy;
  5. kicad-cli DRC with schematic parity: no errors and no unconnected items allowed;
  6. outputs: Gerbers + drill, pick-and-place, BOM, STEP, 3D renders.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from pcbai.design import Design
from pcbai.kicad import FLATPAK_APP, kicad_cli_command

KICAD_SIDE = Path(__file__).resolve().parent / "kicad_side" / "board.py"
FREEROUTING_VERSION = "1.9.0"   # stops after a pass limit and writes a complete session (2.x does not)
TOOLS_DIRS = [Path(__file__).resolve().parents[1] / "tools", Path.home() / ".cache" / "pcbai"]

# Design rules: values used for routing, comfortably above the fab's minimums.
FABS = {
    # hole to copper, JLCPCB pcb-capabilities page: "Via hole to Track 0.2mm", "PTH to Track ...
    # minimum 0.28mm" (0.35 recommended)
    "jlcpcb_4layer": {"min_track": 0.09, "min_clearance": 0.09, "min_via": 0.45, "min_drill": 0.2,
                      "track": 0.15, "clearance": 0.15, "via_diameter": 0.6, "via_drill": 0.3,
                      "hole_clearance": 0.2, "pth_hole_clearance": 0.28},
    "jlcpcb_multilayer": {"min_track": 0.09, "min_clearance": 0.09, "min_via": 0.45, "min_drill": 0.2,
                          "track": 0.15, "clearance": 0.15, "via_diameter": 0.6, "via_drill": 0.3,
                          "hole_clearance": 0.2, "pth_hole_clearance": 0.28},
    "jlcpcb_2layer": {"min_track": 0.127, "min_clearance": 0.127, "min_via": 0.5, "min_drill": 0.3,
                      "track": 0.25, "clearance": 0.2, "via_diameter": 0.7, "via_drill": 0.35},
    "default": {"min_track": 0.127, "min_clearance": 0.127, "min_via": 0.5, "min_drill": 0.3,
                "track": 0.25, "clearance": 0.2, "via_diameter": 0.7, "via_drill": 0.35},
}


# Copper stack-ups, top to bottom: every signal layer sits next to a GND plane (return path),
# the power plane is paired with a GND plane (plane capacitance), symmetric for a flat board.
STACKUPS = {
    2: ["SIG", "GND"],
    4: ["SIG", "GND", "PWR", "SIG"],
    6: ["SIG", "GND", "SIG", "PWR", "GND", "SIG"],
    8: ["SIG", "GND", "SIG", "PWR", "GND", "SIG", "GND", "SIG"],
    10: ["SIG", "GND", "SIG", "SIG", "PWR", "GND", "SIG", "SIG", "GND", "SIG"],
}
MAX_LAYERS = max(STACKUPS)


def copper_layers(n: int) -> list[str]:
    return ["F.Cu"] + [f"In{i}.Cu" for i in range(1, n - 1)] + ["B.Cu"]


def check_layers(n: int) -> int:
    if n not in STACKUPS:
        raise PcbError(f"{n} copper layers: supported are {', '.join(map(str, sorted(STACKUPS)))}")
    return n


class PcbError(RuntimeError):
    pass


@dataclass
class PcbReport:
    pcb: Path
    placed: dict = field(default_factory=dict)
    routing: dict = field(default_factory=dict)
    drc: dict = field(default_factory=dict)
    outputs: list[Path] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    thermal: list = field(default_factory=list)
    plan: dict = field(default_factory=dict)
    sim: dict = field(default_factory=dict)
    assembly: object = None          # pcbai.assembly.Assembly: BOM/placement files and their checks
    mechanical: object = None        # pcbai.mechanical.Mech: heights, 3D models, enclosure fit


# ----------------------------------------------------------------------------- tools

def kicad_python_command(paths: list[Path]) -> list[str]:
    """Python that can `import pcbnew`: KiCad's Flatpak, or a system python with KiCad."""
    for py in ("python3", "python"):
        exe = shutil.which(py)
        if exe and subprocess.run([exe, "-c", "import pcbnew"], capture_output=True).returncode == 0:
            return [exe]
    if shutil.which("flatpak") and subprocess.run(["flatpak", "info", FLATPAK_APP], capture_output=True).returncode == 0:
        cmd = ["flatpak", "run"]
        for p in paths:
            cmd.append(f"--filesystem={p.resolve()}")
        return cmd + ["--command=python3", FLATPAK_APP]
    raise PcbError("no Python with KiCad's pcbnew module found (install KiCad 9+)")


def java_class_version() -> int:
    java = shutil.which("java")
    if not java:
        raise PcbError("Java not found: install a JDK (21 or newer) for Freerouting")
    out = subprocess.run([java, "-version"], capture_output=True, text=True).stderr
    m = re.search(r'version "(\d+)', out)
    major = int(m.group(1)) if m else 17
    return major + 44


def freerouting_jar() -> Path:
    name = f"freerouting-{FREEROUTING_VERSION}.jar"
    for d in TOOLS_DIRS:
        if (d / name).exists():
            return d / name
    if java_class_version() < 61:
        raise PcbError("Freerouting needs Java 17 or newer")
    dest = TOOLS_DIRS[1] / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/freerouting/freerouting/releases/download/v{FREEROUTING_VERSION}/{name}"
    print(f"downloading Freerouting {FREEROUTING_VERSION} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    return dest


def run_kicad_side(stage: str, plan_file: Path, out_dir: Path, extra: list[Path]) -> dict:
    cmd = kicad_python_command([out_dir, KICAD_SIDE.parent, *extra]) + [str(KICAD_SIDE), stage, str(plan_file.resolve())]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0:
        log = "\n".join(ln for ln in (proc.stdout + proc.stderr).splitlines() if "swig/python detected" not in ln)
        raise PcbError(f"KiCad {stage} failed:\n{log[-3000:]}")
    last = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    return json.loads(last[-1]) if last else {}


def strip_plane_nets(dsn: Path, plane_nets: set[str], keep: dict[str, set[str]] | None = None) -> None:
    """Plane nets' pads are fanned out to the planes already: drop them from the router's
    net list, except pads that got no via (kept with their nearest fanned-out partner)."""
    text = dsn.read_text(encoding="utf-8")
    for net in plane_nets:
        name = re.escape(net if re.fullmatch(r"[\w.+-]+", net) and not net[0].isdigit() else f'"{net}"')
        pins = " ".join(sorted((keep or {}).get(net, set())))
        repl = (r"\1(pins " + pins + ")") if pins else r"\1"
        text = re.sub(r"(\(net " + name + r"\s*)\(pins[^)]*\)", lambda m: m.expand(repl), text)
        if pins:
            # what is left of a plane net is a short hop from a small pad to its partner: route it
            # with the default (thin) class, a wide power track would not fit the pad
            text = _move_net_to_default_class(text, name)
    dsn.write_text(text, encoding="utf-8")


def _move_net_to_default_class(text: str, name: str) -> str:
    """Move a net from its (class ...) to kicad_default in a Specctra DSN."""
    tok = r"(?<=[\s(])" + name + r"(?=[\s)]|$)"

    def drop(m: re.Match) -> str:
        head = m.group(0)
        return re.sub(r"\s+" + tok, "", head, count=1) if m.group(1) != "kicad_default" else head
    # class headers: "(class NAME net net ...\n  (circuit" -- only the net list part
    text = re.sub(r"\(class (\S+)((?:\s+(?:\"[^\"]*\"|[^\s()]+))+)", drop, text)
    if not re.search(r"\(class kicad_default(?:\s+(?:\"[^\"]*\"|[^\s()]+))*\s+" + tok, text):
        text = text.replace("(class kicad_default", "(class kicad_default " + name.replace("\\", ""), 1)
    return text


NO_NETWORK = ["-Dhttp.proxyHost=127.0.0.1", "-Dhttp.proxyPort=9", "-Dhttps.proxyHost=127.0.0.1",
              "-Dhttps.proxyPort=9", "-Djava.net.useSystemProxies=false"]


def set_routing_layers(dsn: Path, unused: list[str], drop_planes: bool = False) -> None:
    """Make layers the router must leave alone 'power' layers in the DSN (Freerouting does not
    route on those). With `drop_planes` the plane outlines are removed too: Freerouting 1.9 skips
    plane nets' remaining short hops on boards with inner signal layers when it knows the planes."""
    text = dsn.read_text(encoding="utf-8")
    # differential pairs stay on the outer layers in the autorouter: it cannot change the width
    # per layer, and the outer geometry is the one the net class carries
    for cls in PAIR_CLASSES:
        text = re.sub(r"(\(class " + cls + r"\b[^()]*\(circuit)", r"\1\n        (use_layer F.Cu B.Cu)", text)
    for lname in unused:
        text = re.sub(r"(\(layer " + re.escape(lname) + r"\s*\(type )signal\)", r"\1power)", text)
    if drop_planes:
        text = re.sub(r"\s*\(plane [^\s()]+ \(polygon .*?\)\)", "", text, flags=re.S)
    dsn.write_text(text, encoding="utf-8")


ROUTING_STARTED = "Starting auto-routing"


def route(dsn: Path, ses: Path, passes: int = 40, load_timeout_s: int = 120, timeout_s: int = 1800,
          tries: int = 3) -> str:
    """Freerouting 1.9, headless; analytics off and Java's network blocked (a dead proxy), so
    nothing about the design leaves the machine. It stops when done or after `passes`.
    Freerouting 1.9 now and then dies in its own window code while loading and then hangs: a run
    that has not started routing after `load_timeout_s` is killed and started again. Once routing
    has started a big board may take long (routing, then optimisation): it gets `timeout_s`."""
    import tempfile
    import time
    jar = freerouting_jar()
    cmd = ["java", *NO_NETWORK, "-jar", str(jar), "-de", str(dsn.resolve()), "-do", str(ses.resolve()),
           "-mp", str(passes), "-dct", "0", "-da"]
    log = ""
    for _attempt in range(tries):
        ses.unlink(missing_ok=True)
        with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as out:
            proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, text=True, cwd=dsn.parent)
            t0, why = time.monotonic(), None
            while proc.poll() is None:
                time.sleep(1.0)
                waited = time.monotonic() - t0
                if waited > load_timeout_s:
                    out.seek(0)
                    if ROUTING_STARTED not in out.read():
                        why = f"did not start routing within {load_timeout_s} s (hung while loading)"
                if waited > timeout_s:
                    why = f"still running after {timeout_s} s"
                if why:
                    proc.kill()
                    proc.wait()
                    break
            out.seek(0)
            log = out.read() + (f"\n[pcbai] Freerouting killed: {why}\n" if why else "")
        if why and "loading" not in why:
            break                            # a slow board, not a hang: another try would be as slow
        if not why and ses.exists():
            return log
    raise PcbError(f"Freerouting produced no session file after {tries} tries:\n{log[-3000:]}")


# ----------------------------------------------------------------------------- plan

def kicad_net_names(d: Design, sch: Path | None) -> dict[str, str]:
    """Intended net -> the name KiCad gives it in the schematic ('/USB_D+' for local labels)."""
    if sch is None:
        return {n: n for n in d.circ.nets}
    from pcbai.schematic import export_netlist
    actual = export_netlist(sch)
    by_pins = {frozenset(p for p in pins if p[0] in d.circ.parts): name for name, pins in actual.items()}
    out = {}
    for net, pins in d.circ.nets.items():
        out[net] = by_pins.get(frozenset(pins), net)
    for name, pins in actual.items():   # no-connect pins: KiCad names them unconnected-(...)
        if name.startswith("unconnected-"):
            out[name] = name
            d.circ.nc_nets[name] = set(pins)
    return out


def power_track_width(amps: float, rise_c: float = 10.0, oz: float = 1.0) -> float:
    """IPC-2221 outer-layer track width (mm) for a current, rounded up to 0.05 mm, 0.3-1.0 mm."""
    area_mil2 = (amps / (0.048 * rise_c ** 0.44)) ** (1 / 0.725)
    width_mm = area_mil2 / (1.378 * oz) * 0.0254
    return round(min(1.0, max(0.3, math.ceil(width_mm / 0.05 - 1e-9) * 0.05)), 2)


# dielectric between the top layer and the first plane (mm) and its permittivity, by layer count:
# JLCPCB's standard 1.6 mm stack-ups (JLC04161H-7628: 0.21 mm 7628 prepreg). Set
# board.dielectric_mm / board.er in the spec for another fab.
# dielectric between consecutive copper layers (mm), 1.6 mm boards. 2 and 4 layers: JLCPCB's
# standard stack-ups (4 layers: 7628 prepreg 0.2104 mm, 1.065 mm core). 6-10 layers: a generic
# symmetric 1.6 mm build; put the fab's real stack-up in the spec (board.dielectrics_mm, board.er)
DIELECTRICS = {2: [1.5], 4: [0.2104, 1.065, 0.2104], 6: [0.2, 0.3, 0.4, 0.3, 0.2],
               8: [0.19] * 7, 10: [0.14] * 9}
ER = {2: 4.5, 4: 4.4, 6: 4.3, 8: 4.3, 10: 4.3}
COPPER_T = 0.035
DIELECTRIC = {n: (d[0], ER[n]) for n, d in DIELECTRICS.items()}     # outer layer: h to the plane, er


USB_SKEW_MAX = 1.25
DRU = """(version 1)
(rule "outer pours: one spoke (pads also have a plane via)"
  (layer outer)
  (constraint min_resolved_spokes 1))
"""
# length skew that matters: USB 2.0 high speed ~1.25 mm; CAN and RS-485 bits last 0.1-1 us
# (metres of track), so a few mm do not matter there
SKEW_MAX = {"USB": USB_SKEW_MAX, "CAN": 10.0, "RS485": 10.0, "ETH": 1.25, "LVDS": 0.25, "HDMI": 0.15,
            "PCIE": 0.13, "MIPI": 0.25, "DIFF": 0.5}
# differential pairs the designs make: positive net, negative net, target impedance, net class
PAIR_TYPES = [("USB_D+", "USB_D-", 90.0, "USB"), ("CAN_H", "CAN_L", 120.0, "CAN"),
              ("RS485_A", "RS485_B", 120.0, "RS485")]
PAIR_CLASSES = [t[3] for t in PAIR_TYPES] + ["ETH", "LVDS", "HDMI", "PCIE", "MIPI", "DIFF"]
# any other pair, found by name: X_P/X_N, X+/X-, or P/N after TX/RX/CLK/D<n>; impedance by kind
PAIR_NAME = [re.compile(r"^(?P<b>.+?)_(?P<s>P|N)$"), re.compile(r"^(?P<b>.+?)(?P<s>\+|-)$"),
             re.compile(r"^(?P<b>.*(?:TX|RX|TD|RD|CLK|D\d)\w*?)(?P<s>P|N)$")]
PAIR_KIND = [(re.compile(r"ETH|MDI|RJ45|^T[XD]|^R[XD]", re.I), "ETH", 100.0),
             (re.compile(r"LVDS", re.I), "LVDS", 100.0), (re.compile(r"HDMI|TMDS", re.I), "HDMI", 100.0),
             (re.compile(r"PCIE|PCI_E", re.I), "PCIE", 85.0), (re.compile(r"MIPI|CSI|DSI", re.I), "MIPI", 100.0)]


def find_pairs(nets, spec: dict) -> list[tuple[str, str, float, str]]:
    """Differential pairs of a design: the known buses, the spec's diff_pairs:, then any pair of
    nets whose names differ only in a P/N or +/- suffix."""
    names = set(nets)
    out, seen = [], set()

    def add(p, n, z, kind):
        if p in names and n in names and p not in seen and n not in seen:
            out.append((p, n, z, kind))
            seen.update((p, n))
    for pn, nn, z, kind in PAIR_TYPES:
        add(pn, nn, z, kind)
    for dp in spec.get("diff_pairs", []) or []:
        add(dp["p"], dp["n"], float(dp.get("z", 100)), str(dp.get("kind", "DIFF")).upper())
    for net in sorted(names):
        for rx in PAIR_NAME:
            m = rx.match(net)
            if not m or m.group("s") not in ("P", "+"):
                continue
            mate = net[:m.start("s")] + ("N" if m.group("s") == "P" else "-") + net[m.end("s"):]
            if mate in names:
                kind, z = next(((k, z) for r, k, z in PAIR_KIND if r.search(net)), ("DIFF", 100.0))
                add(net, mate, z, kind)
            break
    return out
# EMI: nets whose edges are fast enough that their return current follows the track
FAST_NET = re.compile(r"USB_D|SCK|SCL|CLK|SWCLK|MCO|OSC|XTAL|SPI|SDIO|ETH|TX|RX|MOSI|MISO|SW_", re.I)
LAYOUT_WHY = {"decoupling": "decoupling capacitor", "bulk": "bulk capacitor",
              "hot_loop": "regulator input loop", "switch_node": "switch node",
              "feedback": "feedback divider", "crystal": "crystal",
              "connector": "connector opening at the board edge, facing out"}
ESD_VALUE = re.compile(r"USBLC|TPD\d|ESD|PESD|SP05|PRTR", re.I)
SHIELD_NET = re.compile(r"SHIELD|CHASSIS|EARTH", re.I)
RETURN_GAP_WARN = 2.0       # mm without a reference plane that is worth a look on a slow net
STITCH_PITCH = (4.0, 6.0)   # edge fence and grid pitch of the GND stitching vias (kicad_side/emi.py)     # mm; common USB 2.0 high-speed intra-pair guideline (50 mil)


def microstrip_z0(w: float, h: float, er: float, t: float = 0.035) -> float:
    """IPC-2141 surface microstrip impedance (ohm); valid for 0.1 < w/h < 2."""
    return 87.0 / math.sqrt(er + 1.41) * math.log(5.98 * h / (0.8 * w + t))


def diff_impedance(w: float, gap: float, h: float, er: float, t: float = 0.035) -> float:
    """IPC-2141 edge-coupled surface microstrip differential impedance (ohm)."""
    return 2 * microstrip_z0(w, h, er, t) * (1 - 0.48 * math.exp(-0.96 * gap / h))


def diff_pair_geometry(z: float, h: float, er: float, gap: float, wmin: float, wmax: float = 0.6):
    """Track width (rounded to 0.01 mm) for impedance `z` at `gap`; None if out of reach."""
    if diff_impedance(wmax, gap, h, er) > z or diff_impedance(wmin, gap, h, er) < z:
        return None
    lo, hi = wmin, wmax
    for _ in range(40):
        mid = (lo + hi) / 2
        if diff_impedance(mid, gap, h, er) > z:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2, 2)


def stripline_z0(w: float, h1: float, h2: float, er: float, t: float = COPPER_T) -> float:
    """Stripline impedance (ohm) between two planes h1 and h2 away: IPC-2141 symmetric stripline
    for each plane spacing, combined in parallel for an off-centre trace (Wadell)."""
    def sym(h):
        return 60.0 / math.sqrt(er) * math.log(1.9 * (2 * h + t) / (0.8 * w + t))
    z1, z2 = sym(h1), sym(h2)
    return 2 * z1 * z2 / (z1 + z2)


def stripline_diff(w: float, gap: float, h1: float, h2: float, er: float, t: float = COPPER_T) -> float:
    """IPC-2141 edge-coupled stripline differential impedance (ohm)."""
    b = h1 + h2 + t
    return 2 * stripline_z0(w, h1, h2, er, t) * (1 - 0.374 * math.exp(-2.9 * gap / b))


def _solve_width(zfun, z: float, wmin: float, wmax: float = 0.6):
    if zfun(wmax) > z or zfun(wmin) < z:
        return None
    lo, hi = wmin, wmax
    for _ in range(40):
        mid = (lo + hi) / 2
        if zfun(mid) > z:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2, 2)


def layer_heights(layers: int, board: dict) -> dict[str, tuple]:
    """For every signal layer: ('microstrip', h) or ('stripline', h1, h2), plus er."""
    roles = STACKUPS[layers]
    names = copper_layers(layers)
    d = [float(x) for x in board.get("dielectrics_mm", DIELECTRICS[layers])]
    if len(d) != layers - 1:
        raise PcbError(f"board.dielectrics_mm needs {layers - 1} values for {layers} layers")
    er = float(board.get("er", ER[layers]))

    def gap(i, j):                     # dielectric + copper between layer i and layer j (i < j)
        return sum(d[i:j]) + (j - i - 1) * COPPER_T
    out = {}
    for i, (name, role) in enumerate(zip(names, roles)):
        if role != "SIG":
            continue
        planes = [j for j, r in enumerate(roles) if r != "SIG"]
        above = [j for j in planes if j < i]
        below = [j for j in planes if j > i]
        if i in (0, layers - 1):
            j = below[0] if i == 0 else above[-1]
            out[name] = ("microstrip", gap(min(i, j), max(i, j)), er)
        elif above and below:
            out[name] = ("stripline", gap(above[-1], i), gap(i, below[0]), er)
        else:
            j = (above or below)[-1 if above else 0]
            out[name] = ("microstrip", gap(min(i, j), max(i, j)), er)      # embedded, one plane
    return out


def pair_on_layer(z: float, geo: tuple, gap0: float, wmin: float) -> dict | None:
    """Width and gap for differential impedance z on one layer; widens the gap if needed."""
    for g in (gap0, 0.25, 0.3, 0.4, 0.5):
        g = max(g, gap0)
        if geo[0] == "microstrip":
            h, er = geo[1], geo[2]
            if h > 0.5:
                return None
            w = _solve_width(lambda w: diff_impedance(w, g, h, er), z, wmin)
            if w:
                return {"model": "microstrip", "w": w, "gap": round(g, 2), "z": round(diff_impedance(w, g, h, er), 1)}
        else:
            h1, h2, er = geo[1], geo[2], geo[3]
            w = _solve_width(lambda w: stripline_diff(w, g, h1, h2, er), z, wmin)
            if w:
                return {"model": "stripline", "w": w, "gap": round(g, 2),
                        "z": round(stripline_diff(w, g, h1, h2, er), 1)}
    return None


BGA_CLEARANCE = 0.1      # mm between items inside a BGA's courtyard (dog-bone vias between 0.8 mm balls)


# Vias inside BGA pads (epoxy filled and copper capped, so solder does not wick down the hole).
# JLCPCB (pcb-capabilities page): "This process is the default for 6-layer and above multilayer
# boards", min. via 0.15 mm hole / 0.25 mm diameter. Other fabs: `fab_options: {via_in_pad: true}`
# (or {via_mm: .., drill_mm: ..}) once the board house confirms it.
VIP_JLC = {"via": 0.25, "drill": 0.15, "source": "JLCPCB: epoxy filled & capped, default on 6+ layers"}


def via_in_pad(spec: dict, layers: int) -> dict | None:
    """The via-in-pad option of a board, or None: the spec's fab_options, else JLCPCB on 6+ layers."""
    opt = (spec.get("fab_options") or {}).get("via_in_pad")
    fab = str(spec.get("fab") or "jlcpcb_multilayer")
    if opt is False:
        return None
    if isinstance(opt, dict):
        return {"via": float(opt.get("via_mm", VIP_JLC["via"])), "drill": float(opt.get("drill_mm", VIP_JLC["drill"])),
                "source": "spec fab_options"}
    if opt is True:
        return dict(VIP_JLC) if fab.startswith("jlcpcb") else {"via": VIP_JLC["via"], "drill": VIP_JLC["drill"],
                                                               "source": "spec fab_options"}
    if fab.startswith("jlcpcb") and layers >= 6:
        return dict(VIP_JLC)
    return None


def bga_rules(parts: list[dict], fab_min: float = 0.09, vip: dict | None = None,
              min_via: float = 0.45, min_drill: float = 0.2) -> str:
    """A local clearance under each BGA: a via in the middle of four 0.8 mm-pitch balls is 0.14 mm
    from them, under the board-wide clearance but above the fab's minimum. With vias in pads, the
    small via-in-pad size is allowed only under a BGA."""
    clr = max(BGA_CLEARANCE, fab_min)
    out = []
    bgas = [q["ref"] for q in parts if "BGA" in (q.get("footprint") or "").upper()]
    for ref in bgas:
        out.append(f'(rule "BGA fan-out under {ref}"\n'
                   f'  (condition "A.intersectsCourtyard(\'{ref}\') && B.intersectsCourtyard(\'{ref}\')")\n'
                   f'  (constraint clearance (min {clr:g}mm)))\n')
    if vip and bgas:
        under = " || ".join(f"A.intersectsCourtyard('{r}')" for r in bgas)
        out.append(f'(rule "via-in-pad size only under a BGA"\n'
                   f'  (condition "A.Type == \'Via\' && !({under})")\n'
                   f'  (constraint via_diameter (min {min_via:g}mm))\n'
                   f'  (constraint hole_size (min {min_drill:g}mm)))\n')
    return "".join(out)


def hole_rules(rules: dict) -> str:
    """Through-hole pins keep the fab's larger hole-to-copper distance (the board setting is the
    via value)."""
    v = rules.get("pth_hole_clearance")
    if not v:
        return ""
    return (f'(rule "plated through-hole to copper"\n'
            f'  (condition "A.Pad_Type == \'Through-hole\'")\n'
            f'  (constraint hole_clearance (min {v:g}mm)))\n')


def pair_rules(diff_pairs: list[dict]) -> str:
    """KiCad custom rules: each pair class's width and gap on every signal layer, so KiCad's
    router uses the impedance geometry of whichever layer the pair is on and DRC checks it."""
    out, done = [], set()
    for dp in diff_pairs:
        for lname, g in dp.get("layers", {}).items():
            if not g or (dp["kind"], lname) in done:
                continue
            done.add((dp["kind"], lname))
            wmax = round(g["w"] * 1.1 + 0.005, 3)
            out.append(f'(rule "{dp["kind"]} {dp["z_target"]:g} ohm on {lname} ({g["model"]})"\n'
                       f'  (layer "{lname}")\n'
                       f'  (condition "A.NetClass == \'{dp["kind"]}\'")\n'
                       f'  (constraint track_width (opt {g["w"]}mm) (max {wmax}mm))\n'
                       f'  (constraint diff_pair_gap (opt {g["gap"]}mm)))')
    return "\n".join(out) + ("\n" if out else "")


def supply_pins(circ) -> dict[str, list[str]]:
    """IC pins that take power (symbol type power_in, not ground): where decoupling belongs."""
    from pcbai.design import GROUND_PIN
    out = {}
    for ref, part in circ.parts.items():
        if not ref.startswith("U"):
            continue
        sym = circ.lib().get(part.lib_id)
        if sym is None:
            continue
        # plus pins with the same name as a power input (symbols often type the repeats 'passive')
        names = {p.name for p in sym.pins if p.type == "power_in" and not GROUND_PIN.match(p.name)}
        pins = sorted({p.number for p in sym.pins if p.name in names})
        if pins:
            out[ref] = pins
    return out


def simulate_board(d: Design, rep: "PcbReport", png: Path, ambient: float) -> None:
    """Heat spreading over the routed board and the bucks' hot-loop emission estimate."""
    from pcbai.design import BUCKS
    from pcbai.simulate import emc_estimate, thermal_map
    from pcbai.thermal import LOAD_CURRENT
    sim = rep.routing.get("sim") or {}
    if not sim:
        return
    sources = {h.ref: h.loss_w for h in rep.thermal}
    rails = {r["name"]: float(r.get("voltage", 3.3)) for r in d.spec.get("power", {}).get("rails", []) or []}
    for e in d.spec.get("parts", []) or []:
        role = e.get("role", "")
        amps = next((a for pat, a in LOAD_CURRENT if re.search(pat, role, re.I)), None)
        if amps and e.get("ref") not in sources:
            sources[e["ref"]] = amps * rails.get(e.get("supply", ""), 3.3)
    rep.sim["thermal"] = thermal_map(rep.plan, sim, sources, ambient, png)
    t = rep.sim["thermal"]
    if t.get("verdict") in ("warning", "error"):
        (rep.problems if t["verdict"] == "error" else rep.warnings).append(
            f"thermal map: board reaches {t['max_c']} C at {t['hotspot']} ({ambient:g} C ambient, still air)")
    loops = []
    for h in rep.thermal:
        if h.kind != "buck":
            continue
        fam = next((v for k, v in BUCKS.items() if h.value.upper().startswith(k)), {})
        m = re.search(r"(\d+(?:\.\d+)?)\s*MHz", " ".join(fam.get("notes", [])))
        loops.append({"ic": h.ref, "fsw": float(m.group(1)) * 1e6 if m else 1e6, "i_out": h.current_a,
                      "duty": min(0.95, h.vout / h.vin) if h.vin else 0.5})
    rep.sim["emc"] = emc_estimate(rep.plan, sim, loops)
    for e in rep.sim["emc"]:
        if e["verdict"] != "ok":
            rep.warnings.append(f"EMC estimate: {e['ic']} hot loop {e['area_mm2']} mm^2 gives {e['field_dbuv']} dBuV/m "
                                f"at {e['f_mhz']} MHz ({e['margin_db']} dB to CISPR 32 class B); shorten the loop")


def make_plan(d: Design, out_dir: Path, name: str, libraries: dict[str, Path] | None = None,
              sch: Path | None = None, placement: str | None = None) -> dict:
    spec = d.spec
    kn = kicad_net_names(d, sch)
    board = spec.get("board", {})
    size = board.get("size_mm", [50, 40])
    layers = int(board.get("layers", 2))
    check_layers(layers)
    fab = FABS.get(spec.get("fab", ""), FABS["default"] if layers == 2 else FABS["jlcpcb_multilayer"])
    circ = d.circ
    parts = []
    for ref, p in circ.parts.items():
        if not p.footprint:
            raise PcbError(f"{ref} ({p.value}) has no footprint")
        fields = dict(p.fields)
        lib_sym = circ.lib().get(p.lib_id)
        in_bom = p.in_bom if p.in_bom is not None else lib_sym.node_flag("in_bom")
        parts.append({"ref": ref, "value": p.value, "footprint": p.footprint, "block": p.block,
                      "fields": fields, "in_bom": in_bom, "datasheet": p.datasheet or "~"})
    nets = {kn[n]: sorted([list(m) for m in members]) for n, members in circ.nets.items()}
    for n, members in circ.nc_nets.items():
        nets[n] = sorted([list(m) for m in members])
    rails = [n for n in d.rails if n != "VBUS"]
    power_nets = sorted({kn[n] for n in circ.nets if n in {"GND", "VBUS", *rails} or n.startswith("SW_")})
    amps = max([float(r.get("current_a") or 0) for r in spec.get("power", {}).get("rails", []) or []] + [1.0])
    # routed at most 0.4 mm wide so it reaches fine-pitch pads (USB-C VBUS), widened after routing
    target = power_track_width(amps)
    classes = {"Power": {"track": min(target, 0.4), "track_target": target, "clearance": fab["clearance"],
                         "nets": power_nets}}
    diff_pairs = []
    for pn, nn, z_target, cls_name in find_pairs(circ.nets, spec):
        h, er = DIELECTRIC.get(layers, (1.5, 4.5))
        h, er = float(board.get("dielectric_mm", h)), float(board.get("er", er))
        gap = round(fab["clearance"] + 0.05, 2)       # coupled, and clear of the checks' safety margin
        w = diff_pair_geometry(z_target, h, er, gap, fab["min_track"]) if h <= 0.5 else None
        pair = {"p": kn[pn], "n": kn[nn], "z_target": z_target, "gap": gap, "kind": cls_name,
                "w": w if w else 0.2, "controlled": bool(w)}
        if w:
            pair["z"] = round(diff_impedance(w, gap, h, er), 1)
        pair["dielectric_mm"], pair["er"] = h, er
        # the geometry on every signal layer (outer microstrip, inner stripline) for KiCad's rules
        heights = layer_heights(layers, {**board, **({"dielectrics_mm": board["dielectrics_mm"]}
                                                   if "dielectrics_mm" in board else {})})
        if "dielectric_mm" in board and "dielectrics_mm" not in board:
            for ln in ("F.Cu", "B.Cu"):
                if ln in heights:
                    heights[ln] = ("microstrip", h, er)
        pair["layers"] = {ln: pair_on_layer(z_target, geo, gap, fab["min_track"]) for ln, geo in heights.items()}
        if w:                                          # outer layers: the routed geometry itself
            for ln in ("F.Cu", "B.Cu"):
                pair["layers"][ln] = {"model": "microstrip", "w": w, "gap": gap, "z": pair["z"]}
        diff_pairs.append(pair)
        if cls_name in classes:                 # several pairs of one kind share its net class
            classes[cls_name]["nets"] += [kn[pn], kn[nn]]
        else:
            classes[cls_name] = {"track": pair["w"], "diff_gap": gap, "clearance": fab["clearance"],
                                 "nets": [kn[pn], kn[nn]]}
    # planes from the stack-up: on 2 layers the bottom is poured with GND (reached by vias) and the
    # top is poured after routing; on 4+ the inner GND/PWR layers are solid planes
    planes = {}
    main_rail = next((r for r in rails if 3.0 <= d.rails[r] <= 3.6), rails[0] if rails else None)
    for lname, role in zip(copper_layers(layers), STACKUPS[layers]):
        if role == "GND":
            planes[lname] = kn.get("GND", "GND")
        elif role == "PWR" and main_rail:
            planes[lname] = kn.get(main_rail, main_rail)
    holes = board.get("mounting_holes", {}) or {}
    constraints = spec.get("constraints", {}) or {}
    hot = [r for r, p in circ.parts.items() if p.block.startswith(("buck_", "ldo_"))]
    sensitive = [r for r, p in circ.parts.items() if p.block.startswith("i2c_device_") and
                 re.search(r"temp|humid|sensor", circ.blocks.get(p.block, ""), re.I)]
    rules = dict(fab)
    vip = via_in_pad(spec, layers)
    if vip:
        rules["via_in_pad"] = vip
    rules.update({"classes": classes, "zone_clearance": 0.25, "zone_min_width": 0.2, "silk_text": 0.8,
                  "silk_line": 0.12,
                  # the "BGA fan-out" rule's local clearance (the repair router keeps it too)
                  "bga_clearance": max(BGA_CLEARANCE, float(fab.get("min_clearance", 0.09)))})
    return {
        "name": name,
        "pcb": str((out_dir / f"{name}.kicad_pcb").resolve()),
        "dsn": str((out_dir / f"{name}.dsn").resolve()),
        "ses": str((out_dir / f"{name}.ses").resolve()),
        "fanout_file": str((out_dir / f"{name}.fanout.json").resolve()),
        "board": {"width": float(size[0]), "height": float(size[1]), "layers": layers,
                  "stackup": STACKUPS[layers],
                  "thickness": float(board.get("thickness_mm", 1.6)),
                  "edge_clearance": float(constraints.get("keep_out_mm", 0.5)),
                  "hole_inset": float(holes.get("inset_mm", 3.5))},
        "rules": rules,
        "parts": parts,
        "nets": nets,
        "planes": planes,
        "inner_signal_layers": [l for l, r in zip(copper_layers(layers), STACKUPS[layers])
                                if r == "SIG" and l not in ("F.Cu", "B.Cu")],
        "gnd_net": kn.get("GND", "GND"),
        "critical_nets": sorted(kn[n] for n in circ.nets if n.startswith("SW_")),
        "diff_pairs": diff_pairs,
        "length_groups": length_groups(d, kn),
        "edge_parts": list(constraints.get("connectors_on_edge", []) or []) + list(d.edge_parts),
        "edge_side": dict(d.edge_parts),
        "no_plane_under": list(getattr(d, "no_plane_under", [])),
        "hot_parts": hot,
        "rails": sorted({kn[n] for n in circ.nets if n in {"VBUS", *rails}}),
        "reg_inputs": {e["ref"]: kn.get(e.get("input", "VBUS"), e.get("input", "VBUS"))
                       for e in d.spec.get("parts", []) or [] if e.get("ref") in circ.parts
                       and circ.parts[e["ref"]].block.startswith(("buck_", "ldo_"))},
        "supply_pins": supply_pins(circ),
        # switching regulators' hot loops (input capacitors to the IC's input and ground pins),
        # measured on the board for the emission estimate; height of the loop over its return plane
        "hot_loops": [{"ic": r, "net": kn.get(vin, vin),
                       "caps": sorted(c for c, q in circ.parts.items() if q.block == circ.parts[r].block
                                      and c.startswith("C") and {vin, "GND"} <= {n for n, pins in circ.nets.items()
                                                                                for ref, _ in pins if ref == c})}
                      for r in hot if circ.parts[r].block.startswith("buck_")
                      for vin in [next((e.get("input", "VBUS") for e in d.spec.get("parts", []) or []
                                        if e.get("ref") == r), "VBUS")]],
        "return_height_mm": next((g[1] for ln, g in layer_heights(layers, board).items()
                                  if ln == "F.Cu" and g[0] == "microstrip"), 1.5) if layers > 2 else 1.5,
        "esd_parts": sorted(r for r, p in circ.parts.items() if ESD_VALUE.search(p.value)),
        "thermal_sensitive": sensitive,
        "libraries": {k: str(v.resolve()) for k, v in (libraries or {}).items()},
        "placement": placement or constraints.get("placement", "standard"),
    }


# ----------------------------------------------------------------------------- checks

def run_drc(pcb: Path, parity: bool = True) -> dict:
    cmd = kicad_cli_command([pcb.parent])
    if cmd is None:
        raise PcbError("kicad-cli not found")
    out = pcb.parent / f"{pcb.stem}_drc.json"
    args = ["pcb", "drc", "--format", "json", "--severity-all", "-o", str(out.resolve())]
    if parity:
        args.append("--schematic-parity")
    proc = subprocess.run(cmd + args + [str(pcb.resolve())], capture_output=True, text=True, timeout=900)
    if not out.exists():
        raise PcbError(f"DRC did not run: {proc.stdout}{proc.stderr}")
    data = json.loads(out.read_text(encoding="utf-8"))
    return data


FOOTPRINT_INTERNAL = {"hole_clearance", "clearance", "silk_over_copper", "silk_overlap", "solder_mask_bridge"}


def _owner(desc: str) -> str | None:
    m = re.search(r" of (\w+)(?: on |$)", desc)
    return m.group(1) if m else None


def footprint_internal(v: dict) -> bool:
    """A violation between two items of the same library footprint (its land pattern as
    published by the manufacturer), not something placement or routing caused."""
    items = v.get("items", [])
    if v.get("type") not in FOOTPRINT_INTERNAL or len(items) != 2:
        return False
    owners = [_owner(i.get("description", "")) for i in items]
    return owners[0] is not None and owners[0] == owners[1] and all("Pad" in i.get("description", "") or
                                                                     "NPTH" in i.get("description", "")
                                                                     for i in items)


def summarize_drc(data: dict) -> dict:
    viol = data.get("violations", [])
    groups = {"violations": [v for v in viol if not footprint_internal(v)],
              "footprint_internal": [dict(v, severity="warning") for v in viol if footprint_internal(v)],
              "unconnected": data.get("unconnected_items", []),
              "parity": data.get("schematic_parity", [])}
    out = {}
    for key, items in groups.items():
        errs = [v for v in items if v.get("severity") == "error"]
        warns = [v for v in items if v.get("severity") == "warning"]
        out[key] = {"errors": len(errs), "warnings": len(warns),
                    "types": sorted({f"{v.get('severity')}:{v.get('type')}" for v in items})}
    return out


# ----------------------------------------------------------------------------- outputs

def fabrication_outputs(pcb: Path, sch: Path | None, layers: int = 2) -> list[Path]:
    cmd = kicad_cli_command([pcb.parent])
    fab = pcb.parent / "fab"
    fab.mkdir(exist_ok=True)
    produced: list[Path] = []
    copper = copper_layers(layers)
    fab_layers = copper + ["F.Paste", "B.Paste", "F.Silkscreen", "B.Silkscreen", "F.Mask", "B.Mask", "Edge.Cuts"]
    for old in fab.glob(f"{pcb.stem}-*.g*"):
        old.unlink()
    jobs = [
        ["pcb", "export", "gerbers", "-o", str(fab.resolve()) + "/", "--layers", ",".join(fab_layers),
         str(pcb.resolve())],
        ["pcb", "export", "drill", "-o", str(fab.resolve()) + "/", "--generate-map", str(pcb.resolve())],
        ["pcb", "export", "pos", "-o", str((fab / f"{pcb.stem}-pos.csv").resolve()), "--format", "csv",
         "--units", "mm", "--side", "both", str(pcb.resolve())],
        ["pcb", "export", "step", "-o", str((pcb.parent / f"{pcb.stem}.step").resolve()), "--subst-models",
         "--force", str(pcb.resolve())],
        ["pcb", "render", "-o", str((pcb.parent / f"{pcb.stem}_top.png").resolve()), "--side", "top",
         "--width", "1600", "--height", "1200", "--quality", "high", str(pcb.resolve())],
        ["pcb", "render", "-o", str((pcb.parent / f"{pcb.stem}_bottom.png").resolve()), "--side", "bottom",
         "--width", "1600", "--height", "1200", "--quality", "high", str(pcb.resolve())],
    ]
    if sch is not None:
        jobs.append(["sch", "export", "bom", "-o", str((fab / f"{pcb.stem}-bom.csv").resolve()),
                     "--fields", "Reference,Value,Footprint,MPN,${QUANTITY}", "--group-by", "Value,Footprint,MPN",
                     "--exclude-dnp", str(sch.resolve())])
        jobs.append(["sch", "export", "pdf", "-o", str((pcb.parent / f"{sch.stem}_schematic.pdf").resolve()),
                     str(sch.resolve())])
    for job in jobs:
        subprocess.run(cmd + job, capture_output=True, text=True, timeout=900)
    for p in sorted(fab.iterdir()) + sorted(pcb.parent.glob(f"{pcb.stem}*.png")) + \
            sorted(pcb.parent.glob("*.step")) + sorted(pcb.parent.glob("*.pdf")):
        produced.append(p)
    return produced


PLACEMENTS = ("standard", "crowded")   # placement rules tried in turn until the board comes out clean


def _badness(rep: PcbReport) -> tuple:
    """How far a routed board is from clean, worst first: DRC errors, connections left open,
    pairs out of guideline, then warnings."""
    errors = sum(s["errors"] for s in rep.drc.values())
    pairs = sum(1 for w in rep.warnings if w.startswith("/") and ("skew" in w or "not routed" in w))
    repairs = sum(1 for w in rep.warnings if w.startswith("repair:"))
    return (errors, repairs, pairs, len(rep.warnings))


def _snapshot(out_dir: Path) -> dict[Path, float]:
    return {f: f.stat().st_mtime for f in out_dir.iterdir() if f.is_file()}


def build_pcb(d: Design, out_dir: Path, name: str, sch: Path | None, libraries: dict[str, Path] | None = None,
              passes: int = 40, outputs: bool = True) -> PcbReport:
    """Place and route the board. The standard placement first; if that leaves DRC errors, open
    connections or pairs out of guideline, the crowded rules (escape ways kept free for fine-pitch
    pins, parts packed by signal) are tried too and the cleaner board is kept. A placement named
    in the spec (constraints.placement) is used alone."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fixed = (d.spec.get("constraints") or {}).get("placement")
    tries = [fixed] if fixed else list(PLACEMENTS)
    before = _snapshot(out_dir)
    best, kept = None, out_dir / ".placement_best"
    for placement in tries:
        rep = _build_once(d, out_dir, name, sch, libraries, passes, placement)
        rep.routing["placement"] = placement
        if best is None or _badness(rep) < _badness(best):
            best = rep
            if placement != tries[-1]:           # keep this board's files while the next one is tried
                shutil.rmtree(kept, ignore_errors=True)
                kept.mkdir()
                for f, t in _snapshot(out_dir).items():
                    if before.get(f) != t:
                        shutil.copy2(f, kept / f.name)
            else:
                shutil.rmtree(kept, ignore_errors=True)
        if not _badness(best)[:3] == (0, 0, 0):
            continue
        if best is rep:
            shutil.rmtree(kept, ignore_errors=True)
        break
    if kept.exists():                            # an earlier board was better: put its files back
        for f in kept.iterdir():
            shutil.copy2(f, out_dir / f.name)
        shutil.rmtree(kept, ignore_errors=True)
    for it in best.routing.get("silk_issues", []):
        best.warnings.append(f"silkscreen: {it['ref']} reference {it['issue']}")
    if outputs:
        fill_models(d, best)
        best.outputs = fabrication_outputs(best.pcb, sch, int(best.plan["board"]["layers"]))
        assembly_and_mechanics(d, best, out_dir, name)
    return best


def length_groups(d: Design, kn: dict) -> list[dict]:
    """Nets matched in length after routing: the recipes' groups (RMII) and the spec's own
    (`length_groups: [{name, nets: [...], tolerance_mm}]`, e.g. a parallel bus)."""
    out = []
    for g in list(d.length_groups) + list(d.spec.get("length_groups", []) or []):
        nets = [kn.get(n, n) for n in g.get("nets", []) if n in d.circ.nets]
        if len(nets) >= 2:
            out.append({"name": str(g.get("name", "group")), "nets": nets,
                        "tolerance_mm": float(g.get("tolerance_mm", 5.0))})
    return out


def part_heights(spec: dict) -> dict[str, float]:
    """ref -> body height (mm) from the spec: parts[].height_mm, then mechanical.heights."""
    out = {str(p["ref"]): float(p["height_mm"]) for p in spec.get("parts", []) or []
           if isinstance(p, dict) and p.get("height_mm") is not None and p.get("ref")}
    out.update({str(k): float(v) for k, v in ((spec.get("mechanical") or {}).get("heights") or {}).items()})
    return out


def fill_models(d: Design, rep: PcbReport) -> None:
    """3D models the KiCad library lacks: built by the footprint generator, or a placeholder box."""
    from pcbai import modelfill
    try:
        got = modelfill.fill(rep.pcb, part_heights(d.spec))
    except Exception as exc:                 # never lose a routed board over a 3D model
        rep.warnings.append(f"3D models: could not fill missing models ({exc})")
        return
    rep.routing["models_made"] = got.made
    rep.routing["models_notes"] = got.notes
    rep.warnings += got.warnings


def assembly_and_mechanics(d: Design, rep: PcbReport, out_dir: Path, name: str) -> None:
    """Board-house assembly files + assembly map, then the 3D check of the exported STEP."""
    from pcbai import assembly, mechanical
    rows = rep.routing.get("assembly", [])
    if not rows:
        return
    cfg = d.spec.get("assembly") or {}
    fab = out_dir / "fab"
    a = assembly.write_jlc(rows, d.circ, fab, name, cfg, fab / f"{name}-pos.csv")
    png = assembly.assembly_map(rows, rep.plan["board"], out_dir / f"{name}_assembly.png")
    if png:
        a.files.append(png)
    rep.assembly = a
    rep.outputs += [f for f in a.files if f not in rep.outputs]
    rep.problems += a.problems
    rep.warnings += a.warnings
    step = out_dir / f"{name}.step"
    if not step.exists():
        rep.warnings.append("mechanical: no STEP export, heights and enclosure fit not checked")
        return
    refs = {r["ref"]: r["side"] for r in rows if r["pads"] and not r["dnp"]}
    try:
        m = mechanical.check(step, refs, d.spec.get("mechanical") or {},
                             float(rep.plan["board"].get("thickness", 1.6)),
                             {r["ref"] for r in rows if r.get("has_model", True)})
    except Exception as exc:                 # an unreadable STEP must not lose the board
        rep.warnings.append(f"mechanical: STEP check failed ({exc})")
        return
    rep.mechanical = m
    rep.problems += m.problems
    rep.warnings += m.warnings


def _build_once(d: Design, out_dir: Path, name: str, sch: Path | None, libraries: dict[str, Path] | None,
                passes: int, placement: str) -> PcbReport:
    plan = make_plan(d, out_dir, name, libraries, sch, placement)
    plan_file = out_dir / f"{name}.plan.json"
    plan_file.write_text(json.dumps(plan, indent=1), encoding="utf-8")
    extra = list((libraries or {}).values())
    rep = PcbReport(Path(plan["pcb"]))
    rep.plan = plan
    for f in (plan["ses"],):
        Path(f).unlink(missing_ok=True)
    placed = run_kicad_side("place", plan_file, out_dir, extra)
    rep.placed = placed.get("placed", {})
    rep.routing["fanout_vias"] = placed.get("fanout_vias", 0)
    rep.routing["bga"] = placed.get("bga", {})
    for ref, b in rep.routing["bga"].items():
        if b["failed"]:
            rep.warnings.append(f"BGA {ref}: no room for a dog-bone via at balls {', '.join(b['failed'])}")
        if b.get("via_in_pad"):
            vip = plan["rules"]["via_in_pad"]
            rep.routing.setdefault("fab_notes", []).append(
                f"{ref}: {b['via_in_pad']} vias in ball pads ({vip['via']:g}/{vip['drill']:g} mm): order them "
                f"epoxy filled and copper capped ({vip['source']})")
    if placed.get("fanout_failed"):
        rep.warnings.append("no room for a plane via at " + ", ".join(placed["fanout_failed"]) +
                            "; routed to the nearest pad of the same net instead")
    for dp in placed.get("diff_pairs", []):
        rep.routing.setdefault("diff_pairs", []).append(dp)
        pair = next(p for p in plan["diff_pairs"] if p["p"] == dp["p"])
        if not dp.get("ok") and dp.get("reason", "").startswith("fewer than two parts"):
            continue        # e.g. USB-C used for power only: D+/D- just join at the connector
        if dp.get("ok") and set(dp.get("chain", [])[1:]) <= set(plan.get("esd_parts", [])):
            continue        # the pair stops at its ESD clamp (no receiver on the board): nothing to match
        if not dp.get("ok"):
            rep.warnings.append(f"{dp['p']}/{dp['n']} not routed as a coupled pair ({dp.get('reason')}); "
                                "left to the autorouter")
        elif abs(dp.get("skew_mm", 0)) > SKEW_MAX.get(pair.get("kind"), USB_SKEW_MAX):
            rep.warnings.append(f"{dp['p']}/{dp['n']}: length skew {dp['skew_mm']} mm after matching "
                                f"(guideline {SKEW_MAX.get(pair.get('kind'), USB_SKEW_MAX)} mm)")
        blocks = {q["ref"]: q["block"] for q in plan["parts"]}
        if not pair["controlled"] and any(blocks.get(r, "").startswith("mcu") for r in dp.get("chain", [])):
            rep.warnings.append(f"{dp['p']}/{dp['n']}: impedance not controlled ({pair['dielectric_mm']} mm to the "
                                "ground plane on this stack-up); fine for USB full speed, not for high speed")
    # thermal: regulator losses -> junction temperature; thermal pads and vias from the board
    from pcbai.thermal import regulator_heat
    ambient = float(d.spec.get("board", {}).get("ambient_c", 40.0))
    rep.thermal = regulator_heat(d, int(plan["board"]["layers"]), ambient)
    rep.routing["thermal_vias"] = placed.get("thermal_vias", 0)
    rep.routing["thermal_pads"] = placed.get("thermal_pads", [])
    for h in rep.thermal:
        if h.verdict == "error":
            rep.problems.append(f"thermal: {h.line()} (use a buck, a bigger package or less current)")
        elif h.verdict == "warning":
            rep.warnings.append(f"thermal: {h.line()}")
    if rep.routing["thermal_vias"]:
        rep.warnings.append(f"thermal: {rep.routing['thermal_vias']} vias in exposed pads "
                            f"({', '.join(rep.routing['thermal_pads'])}); order them tented or plugged "
                            "so solder does not wick into them")
    keep: dict[str, set[str]] = {}
    for net, a, b in placed.get("route_pairs", []):
        keep.setdefault(net, set()).update({a, b})
    strip_plane_nets(Path(plan["dsn"]), set(plan["planes"].values()), keep)
    # every GND pad also has its own via to the plane, so the outer pours are a second path:
    # one thermal spoke there is enough when tracks block the others
    (out_dir / f"{name}.kicad_dru").write_text(DRU + hole_rules(plan["rules"]) + pair_rules(plan.get("diff_pairs", [])) + bga_rules(plan["parts"], plan["rules"].get("min_clearance", 0.09), plan["rules"].get("via_in_pad"), plan["rules"]["min_via"], plan["rules"]["min_drill"]), encoding="utf-8")
    pro = out_dir / f"{name}.kicad_pro"
    if not pro.exists():
        pro.write_text(json.dumps({"meta": {"filename": pro.name, "version": 1}}, indent=2) + "\n", encoding="utf-8")
    # route on the outer layers first (inner signal layers then become GND pours); only if that
    # leaves connections open, route again with the inner signal layers
    inner = plan["inner_signal_layers"]
    dsn, placed_pcb = Path(plan["dsn"]), out_dir / f"{name}.placed.kicad_pcb"
    base_dsn = dsn.read_text(encoding="utf-8")
    shutil.copyfile(rep.pcb, placed_pcb)
    attempts = [inner, []] if inner else [[]]
    for i, unused in enumerate(attempts):
        dsn.write_text(base_dsn, encoding="utf-8")
        set_routing_layers(dsn, unused, drop_planes=bool(inner) and not unused)
        if i:
            shutil.copyfile(placed_pcb, rep.pcb)
        log = route(dsn, Path(plan["ses"]), passes=passes)
        (out_dir / f"{name}_freerouting.log").write_text(log, encoding="utf-8")
        rep.routing = {k: rep.routing[k] for k in ("fanout_vias", "diff_pairs", "thermal_vias", "thermal_pads", "bga", "fab_notes")
                       if k in rep.routing}
        rep.routing.update(run_kicad_side("import", plan_file, out_dir, extra))
        rep.routing["routing_layers"] = [l for l in copper_layers(plan["board"]["layers"])
                                         if l not in unused and l not in plan["planes"] or l in ("F.Cu", "B.Cu")]
        data = run_drc(rep.pcb, parity=sch is not None)
        if i + 1 == len(attempts) or not summarize_drc(data)["unconnected"]["errors"]:
            break
    placed_pcb.unlink(missing_ok=True)
    rep.drc = summarize_drc(data)
    dead = rep.routing.get("dead_vias", [])
    for dp in rep.routing.get("diff_pairs", []):
        lost = [xy for xy in dp.get("return_vias", []) if any(abs(xy[0] - v["xy"][0]) < 0.02 and
                                                           abs(xy[1] - v["xy"][1]) < 0.02 for v in dead)]
        if lost:
            dp["return_vias_lost"] = lost
            rep.warnings.append(f"{dp['p']}/{dp['n']}: the ground via at its layer change {lost} reached only one "
                                "ground layer and was removed; the return current crosses at the nearest "
                                "stitching via or decoupling capacitor: keep one within 2 mm")
    for g in rep.routing.get("length_groups", []):
        if not g.get("ok", True):
            rep.warnings.append(f"length group {g['name']}: lengths differ by {g['spread_mm']} mm after tuning "
                                f"(tolerance {g['tolerance_mm']} mm; no room for more serpentine): "
                                + ", ".join(f"{n} {L} mm" for n, L in g["after"].items()))
    simulate_board(d, rep, out_dir / f"{name}_thermal.png", ambient)
    for key, s in rep.drc.items():
        if s["errors"]:
            rep.problems.append(f"DRC {key}: {s['errors']} errors ({', '.join(t for t in s['types'] if t.startswith('error'))})")
        if s["warnings"]:
            rep.warnings.append(f"DRC {key}: {s['warnings']} warnings ({', '.join(t for t in s['types'] if t.startswith('warning'))})")
    # return path: fast signals need an unbroken plane under them; others only no long gaps
    fast = {n for dp in plan.get("diff_pairs", []) for n in (dp["p"], dp["n"])} | set(plan.get("critical_nets", []))
    fast |= {n for n in rep.routing.get("net_length", {}) if FAST_NET.search(n.split("/")[-1])}
    rep.routing["return_path_issues"] = []
    power_nets = set(plan["rules"]["classes"].get("Power", {}).get("nets", []))
    for rp in rep.routing.get("return_path", []):
        name = rp["net"].split("/")[-1]
        if SHIELD_NET.search(name) or not rp["gap_mm"] or (rp["net"] in power_nets and rp["net"] not in fast):
            continue            # supplies carry DC: their return path is the plane anyway
        if rp["net"] in fast or rp["max_gap_mm"] >= RETURN_GAP_WARN:
            rep.routing["return_path_issues"].append(rp)
            rep.warnings.append(f"return path: {name} runs {rp['gap_mm']} mm without a plane on the next layer "
                                f"(longest {rp['max_gap_mm']} mm at x={rp['at'][0]}, y={rp['at'][1]})"
                                + (" - a fast signal" if rp["net"] in fast else ""))
    if rep.routing.get("stitch_vias"):
        rep.routing["stitch_pitch_mm"] = STITCH_PITCH
    for it in rep.routing.get("repaired", []):
        if not it["ok"]:
            rep.warnings.append(f"repair: could not join {it['net'].split('/')[-1]} from {it['from']} to {it['to']}")
    for it in rep.routing.get("layout", []):
        if not it["ok"] and it["kind"] == "connector" and "faces" in it.get("note", ""):
            rep.warnings.append(f"placement: {it['ref']} {it['note']} (plug or wire would go in from the board side)")
        elif not it["ok"]:
            rep.warnings.append(f"placement: {it['ref']} is {it['dist_mm']} mm from {it['target']} "
                                f"({LAYOUT_WHY[it['kind']]}; aim for {it['limit_mm']} mm or less)")
    usb = plan["rules"]["classes"].get("USB", {}).get("nets")
    routed_pair = any(dp.get("ok") for dp in rep.routing.get("diff_pairs", []))
    usb_pair = next((dp for dp in rep.routing.get("diff_pairs", []) if dp.get("ok") and usb and dp["p"] == usb[0]), None)
    if usb_pair:
        rep.routing["usb_mismatch_mm"] = abs(usb_pair["skew_mm"])
    elif usb and not routed_pair and usb[0] in rep.routing.get("net_length", {}):
        lp, ln = rep.routing["net_length"][usb[0]], rep.routing["net_length"].get(usb[1], 0)
        rep.routing["usb_mismatch_mm"] = round(abs(lp - ln), 2)
        # full speed (12 Mbit/s): a few mm do not matter; high speed would need < ~1.5 mm
        if abs(lp - ln) > 10:
            rep.warnings.append(f"USB_D+/USB_D- length mismatch {abs(lp - ln):.1f} mm (over 10 mm)")
    return rep
