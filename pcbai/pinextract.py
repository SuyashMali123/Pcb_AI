"""Rule-based pin table extraction from datasheet text.

Finds the pin description pages ("Pin Configuration and Functions", "Pin
Descriptions", ...) and parses rows in the two common layouts:

    number first   1, 2   SW    Switch node ...           (ADI, Maxim, many others)
    name first     VIN    1  2  I   Input supply ...       (TI, Microchip; one number
                                                           column per package)

When the expected pin count is known (from the footprint) the page and number column
that best cover pins 1..N are chosen. Every row keeps its source line so the person
confirming the table can check it. This is the baseline for the trained extractor.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pcbai.symbol import TYPE_ALIASES, PIN_TYPES, Pin, natural_key, normalize_type

PAGE_TERMS = {
    "pin configuration": 5, "pin functions": 5, "pin description": 6, "pin descriptions": 6,
    "pin assignment": 5, "terminal functions": 5, "pin definitions": 5, "pinout": 3,
    "pin function": 4, "pin information": 4, "pin out": 2, "signal description": 3,
    "i/o": 1, "description": 0.5, "name": 0.5,
}
NOT_NAMES = {
    "PIN", "PINS", "NO", "NO.", "NAME", "TYPE", "DESCRIPTION", "FUNCTION", "TABLE", "FIGURE",
    "NOTE", "NOTES", "THE", "AND", "FOR", "TOP", "VIEW", "BOTTOM", "SIDE", "PAGE", "SEE", "TO",
    "OF", "IN", "IS", "A", "AN", "IF", "ON", "OR", "WITH", "THIS", "WHEN", "MIN", "MAX", "TYP",
    "UNIT", "UNITS", "MM", "V", "MA", "NUMBER", "SIGNAL", "PACKAGE", "TERMINAL", "I/O", "IO",
}
NUM_TOKEN = r"(?:\d{1,3}|[A-HJ-NPR-W]\d{1,2})"
NUMLIST = NUM_TOKEN + r"(?:\s*(?:,|–|-|to|and)\s*" + NUM_TOKEN + r")*"
NAME_TOKEN = r"(?:~?[A-Za-z][A-Za-z0-9_/+\-.#]{0,20}(?:\([A-Za-z0-9_/]{1,10}\))?)"
TYPE_WORDS = sorted({k.upper() for k in TYPE_ALIASES} | {t.upper() for t in PIN_TYPES}, key=len, reverse=True)
TYPE_TOKEN = r"(?:" + "|".join(re.escape(t) for t in TYPE_WORDS if t not in ("-", "A", "B", "S", "Z", "G", "P")) + r"|[AIOPGSZB]|—|-)"

EP_NAME_RE = re.compile(r"^(?:EP|EPAD|PAD|E-?PAD|THERMAL\s*PAD|EXPOSED\s*PAD|PowerPAD)$", re.I)
EP_LINE_RE = re.compile(r"\b(exposed (?:thermal )?pad|thermal pad|powerpad|EPAD)\b", re.I)


@dataclass
class PinRow:
    numbers: list[str]
    name: str
    type: str | None
    text: str
    page: int
    column: int = 0


@dataclass
class PinTable:
    pins: list[Pin]
    page: int | None
    rows: list[PinRow] = field(default_factory=list)
    coverage: float = 0.0
    notes: list[str] = field(default_factory=list)


def expand_numbers(text: str) -> list[str]:
    """'1, 2' -> [1, 2]; '4–7' / '4-7' / '4 to 7' -> 4..7; 'A1' stays."""
    out: list[str] = []
    for part in re.split(r"\s*(?:,|and)\s*", text.strip()):
        m = re.fullmatch(r"(\d{1,3})\s*(?:–|-|to)\s*(\d{1,3})", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if a < b and b - a <= 64:
                out.extend(str(i) for i in range(a, b + 1))
                continue
        out.extend(t for t in re.findall(NUM_TOKEN, part))
    return out


def clean_name(name: str) -> str:
    name = name.strip().rstrip(".,;:")
    name = re.sub(r"\((?:\d|Note\s*\d+)\)$", "", name)  # footnote markers: P00(1)
    return name


def plausible_name(name: str) -> bool:
    n = name.strip("~")
    if n.upper() in NOT_NAMES or len(n) > 22:
        return False
    if re.fullmatch(r"\d+(\.\d+)?", n):
        return False
    # pin names are mostly upper case or contain digits / underscores / slashes
    letters = re.sub(r"[^A-Za-z]", "", n)
    if not letters:
        return False
    upper_share = sum(c.isupper() for c in letters) / len(letters)
    return upper_share >= 0.6 or bool(re.search(r"[\d_/+#]", n)) or n.lower().startswith(("n", "v"))


def page_score(text: str) -> float:
    low = text.lower()
    score = 0.0
    for term, w in PAGE_TERMS.items():
        if term in low:
            score += w
    return score


COL = r"(?:" + NUMLIST.replace(r"\s*", "") + r"|—|-|N/A)"
COLS_FIRST_RE = re.compile(r"^\s*((?:" + COL + r"\s+)+)(" + NAME_TOKEN + r")(?:\s+(" + TYPE_TOKEN + r"))?(?:\s+(.*))?$")
NAME_COLS_RE = re.compile(r"^\s*(" + NAME_TOKEN + r")((?:\s+" + COL + r")+)(?:\s+(" + TYPE_TOKEN + r"))?(?:\s+(.*))?$")
PAREN_RE = re.compile(r"^\s*(" + NAME_TOKEN + r")\s*\((?:Pins?|Pin\s*Nos?\.?)\s*(" + NUMLIST + r")[^)]*\)\s*:", re.I)


def _normalise(line: str) -> str:
    line = line.replace("\u2212", "-").replace("\u2013", "–").replace("\u2014", "—").strip()
    line = re.sub(r"(?<=\w)\s*,\s*(?=\d)", ",", line)          # '1, 2' -> '1,2'
    line = re.sub(r"(?<=\d)\s*[–-]\s*(?=\d)", "–", line)        # '4 - 7' -> '4–7'
    line = re.sub(r"(?<=\d)\s+to\s+(?=\d)", "–", line)
    return line


def parse_rows(text: str, page: int) -> list[PinRow]:
    rows: list[PinRow] = []
    for raw in text.splitlines():
        line = _normalise(raw)
        if not line or len(line) > 400:
            continue
        m = PAREN_RE.match(line)
        if m and plausible_name(m.group(1)):
            nums = expand_numbers(m.group(2))
            if nums:
                rows.append(PinRow(nums, clean_name(m.group(1)), None, line, page, 0))
                continue
        m = COLS_FIRST_RE.match(line)
        if m and plausible_name(m.group(2)):
            cols = m.group(1).split()
            added = False
            for ci, col in enumerate(cols):
                if col in ("—", "-", "N/A"):
                    continue
                nums = expand_numbers(col)
                if nums:
                    rows.append(PinRow(nums, clean_name(m.group(2)), m.group(3), line, page, ci))
                    added = True
            if added:
                continue
        m = NAME_COLS_RE.match(line)
        if m and plausible_name(m.group(1)):
            for ci, col in enumerate(m.group(2).split()):
                if col in ("—", "-", "N/A"):
                    continue
                nums = expand_numbers(col)
                if nums:
                    rows.append(PinRow(nums, clean_name(m.group(1)), m.group(3), line, page, 100 + ci))
    return rows


def _candidate_tables(rows: list[PinRow]) -> list[tuple[int, int, dict[str, PinRow]]]:
    """Group rows by (page, number column) into number -> row maps."""
    groups: dict[tuple[int, int], dict[str, PinRow]] = {}
    for r in rows:
        g = groups.setdefault((r.page, r.column), {})
        for n in r.numbers:
            g.setdefault(n, r)
    return [(p, c, g) for (p, c), g in groups.items()]


def _table_score(mapping: dict[str, object], expected: int | None) -> float:
    nums = [n for n in mapping if n.isdigit()]
    if not nums:
        return 0.0
    if expected:
        hit = sum(1 for n in nums if 1 <= int(n) <= expected)
        extra = len(nums) - hit
        return hit / expected - 0.5 * extra / expected
    # unknown count: prefer a contiguous 1..k run
    k = 0
    while str(k + 1) in mapping:
        k += 1
    return k / max(len(nums), 1) * min(k, 40) / 40


def extract_pin_table(pages: list[str], expected_pins: int | None = None,
                      has_ep: bool = False, max_pages: int = 6) -> PinTable:
    """Extract the pin table. expected_pins counts numbered pins (exposed pad excluded)."""
    ranked = sorted(range(len(pages)), key=lambda i: -page_score(pages[i]))
    chosen = [i for i in ranked[:max_pages] if page_score(pages[i]) > 0]
    rows: list[PinRow] = []
    for i in chosen:
        rows += parse_rows(pages[i], i + 1)
        if i + 1 < len(pages) and (i + 1) not in chosen:  # tables continue on the next page
            rows += parse_rows(pages[i + 1], i + 2)
    if not rows:
        return PinTable([], None, notes=["no pin table rows found"])

    # best single (page, column) table, then fill gaps from other pages/columns
    tables = sorted(_candidate_tables(rows), key=lambda t: -_table_score(t[2], expected_pins))
    best_page, best_col, mapping = tables[0]
    mapping = dict(mapping)
    for page, col, other in tables[1:]:
        if abs(page - best_page) > 1 or col != best_col:
            continue
        for n, r in other.items():
            mapping.setdefault(n, r)
    if expected_pins:
        mapping = {n: r for n, r in mapping.items() if not n.isdigit() or 1 <= int(n) <= expected_pins}

    pins: list[Pin] = []
    notes: list[str] = []
    for n in sorted(mapping, key=natural_key):
        r = mapping[n]
        try:
            ptype, inferred = normalize_type(r.type if r.type not in ("—", "-") else None, r.name)
        except Exception:  # noqa: BLE001 - odd type token: infer from the name
            ptype, inferred = normalize_type(None, r.name)
        pins.append(Pin(n, r.name, ptype, inferred_type=inferred))

    if has_ep:
        ep_row = next((r for r in rows if EP_NAME_RE.match(r.name)), None)
        ep_name = "EP"
        page_text = "\n".join(pages[i] for i in chosen)
        m = re.search(r"(?:exposed (?:thermal )?pad|thermal pad|powerpad|EPAD)[^\n]{0,80}?\b(GND|AGND|PGND|VSS|ground)\b",
                      page_text, re.I)
        if m:
            ep_name = "GND" if m.group(1).lower() == "ground" else m.group(1).upper()
        number = str((expected_pins or len(pins)) + 1)
        pins.append(Pin(number, ep_name, "passive" if ep_name == "EP" else "power_in", inferred_type=True))
        notes.append(f"exposed pad added as pin {number} ({ep_name})" + (f" from {ep_row.text!r}" if ep_row else ""))

    coverage = _table_score({p.number: 1 for p in pins if p.number.isdigit()}, expected_pins) if expected_pins else 0.0
    if expected_pins:
        missing = [str(i) for i in range(1, expected_pins + 1) if str(i) not in mapping]
        if missing:
            notes.append(f"pins not found: {', '.join(missing[:20])}{' ...' if len(missing) > 20 else ''}")
    return PinTable(pins, best_page, rows=list(mapping.values()), coverage=coverage, notes=notes)
