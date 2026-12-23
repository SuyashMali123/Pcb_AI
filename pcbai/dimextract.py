"""Rule-based package dimension extraction from datasheet page text.

Two sources of evidence:

1. **Dimension tables** (JEDEC letters): rows such as ``A1 0.00 0.02 0.05`` or
   ``E1 4.30 4.40 4.50``. The letter says what the value is, so these are trusted.
2. **Drawing callouts**: values printed on the drawing, ``3.00 ±0.10``, ``0.17 – 0.27``,
   ``1.10 MAX``, ``0.50 BSC`` or stacked max/min pairs. These carry no label; they are
   assigned to parameters by closeness to a reference value (from a similar known
   package) and by what the value type allows (BSC -> pitch, MAX -> heights).

Everything returned carries its source text so a person can confirm it. This is the
rule-based baseline; the trained model replaces the assignment step later.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

NUM = r"\d*\.\d+|\d+"
INCH_PAREN_RE = re.compile(r"\(\s*\.?\d*\.\d+[^()]*\)|\[\s*\.?\d*\.\d+[^\[\]]*\]")
DASHES = "\u2013\u2014\u2212~"

# JEDEC letter -> parameter, per family. D is along the pin rows of dual packages.
TABLE_MAP = {
    "gullwing": {
        "A": "overall_height", "A1": "body_pcb_gap", "A2": "body_height",
        "b": "lead_width", "bp": "lead_width", "c": "lead_height", "Lp": "lead_len",
        "D": "body_size_y", "E": "overall_size_x", "E1": "body_size_x", "HE": "overall_size_x",
        "e": "pitch", "L": "lead_len", "L1": None,
    },
    "gullwing_quad": {
        "A": "overall_height", "A1": "body_pcb_gap", "A2": "body_height",
        "b": "lead_width", "bp": "lead_width", "c": "lead_height", "Lp": "lead_len",
        "D": "overall_size_y", "D1": "body_size_y", "E": "overall_size_x", "E1": "body_size_x",
        "HD": "overall_size_y", "HE": "overall_size_x", "e": "pitch", "L": "lead_len",
    },
    "no_lead": {
        "A": "overall_height", "A1": "body_pcb_gap", "A3": "lead_height", "c": "lead_height",
        "b": "lead_width", "bp": "lead_width", "D": "body_size_y", "E": "body_size_x",
        "D2": "EP_size_y", "E2": "EP_size_x", "Dh": "EP_size_y", "Eh": "EP_size_x",
        "e": "pitch", "L": "lead_len", "Lp": "lead_len",
    },
}
TABLE_ROW_RE = re.compile(
    r"^\s*(A1|A2|A3|A|b1|bp|b|c1|c|D1|D2|Dh|D|E1|E2|Eh|E|HD|HE|e|Lp|L1|L)\s*[:=]?\s+"
    r"((?:(?:" + NUM + r")\s*(?:BSC|REF|TYP|NOM|MAX|MIN|-|–|—)?\s*){1,6})\s*$"
)

# Which value qualifiers each parameter accepts in drawing callouts.
HEIGHT_KEYS = ("overall_height", "body_height", "body_pcb_gap", "lead_height")
SIZE_KEYS = ("body_size_x", "body_size_y", "overall_size_x", "overall_size_y", "EP_size_x", "EP_size_y")


@dataclass
class Dim:
    min: float | None = None
    nom: float | None = None
    max: float | None = None

    @property
    def center(self) -> float:
        if self.nom is not None:
            return self.nom
        vals = [v for v in (self.min, self.max) if v is not None]
        return sum(vals) / len(vals)

    def as_dict(self) -> dict[str, float]:
        return {k: v for k, v in (("min", self.min), ("nom", self.nom), ("max", self.max)) if v is not None}


@dataclass
class Candidate:
    dim: Dim
    kind: str          # tol | range | max | min | basic | pair | single | table
    text: str
    label: str | None = None   # JEDEC letter for table rows
    count: int | None = None   # '24X 0.30' -> 24 (how many times the feature repeats)


@dataclass
class Extracted:
    value: Dim
    source: str        # "table" | "drawing" | "template" | "hint"
    text: str
    confidence: float


@dataclass
class Extraction:
    dims: dict[str, Extracted] = field(default_factory=dict)
    candidates: list[Candidate] = field(default_factory=list)
    table_rows: int = 0
    notes: list[str] = field(default_factory=list)


def _f(s: str) -> float:
    return float(s)


def clean_text(text: str) -> str:
    """Drop inch values in parentheses/brackets and normalise dashes and ±."""
    text = INCH_PAREN_RE.sub(" ", text)
    for d in DASHES:
        text = text.replace(d, "–")
    return text.replace("+/-", "±").replace("+-", "±")


def parse_table_rows(text: str) -> list[Candidate]:
    """JEDEC-letter rows: letter followed by 1-6 numbers (mm and maybe inch columns)."""
    out: list[Candidate] = []
    for line in text.splitlines():
        m = TABLE_ROW_RE.match(line)
        if not m:
            continue
        label, rest = m.group(1), m.group(2)
        nums = [_f(x) for x in re.findall(NUM, rest)]
        quals = re.findall(r"BSC|REF|TYP|NOM|MAX|MIN", rest.upper())
        if len(nums) >= 4:
            # mm and inch columns side by side: keep the triple/pair that is larger
            half = len(nums) // 2
            a, b = nums[:half], nums[half:half * 2]
            nums = a if sum(a) >= sum(b) else b
        nums = nums[:3]
        if any(v > 60 for v in nums):
            continue
        if len(nums) == 3:
            lo, nom, hi = nums
            if not lo <= nom <= hi:
                continue
            dim = Dim(lo, nom, hi)
        elif len(nums) == 2:
            lo, hi = sorted(nums)
            if "NOM" in quals or "TYP" in quals:
                dim = Dim(lo, hi, None) if nums[0] <= nums[1] else Dim(None, lo, hi)
            else:
                dim = Dim(lo, None, hi)
        else:
            v = nums[0]
            if "MAX" in quals:
                dim = Dim(None, None, v)
            elif "MIN" in quals:
                dim = Dim(v, None, None)
            else:
                dim = Dim(v, v, v)
        out.append(Candidate(dim, "table", line.strip(), label))
    return out


TOL_RE = re.compile(r"(?<![\d.])(" + NUM + r")\s*±\s*(" + NUM + r")")
RANGE_RE = re.compile(r"(?<![\d.±])(" + NUM + r")\s*–\s*(" + NUM + r")(?![\d.])")
QUAL_RE = re.compile(r"(?<![\d.±–])(" + NUM + r")\s*(MAX|MIN|BSC|TYP|REF|NOM)\b|\b(MAX|MIN)\.?\s*(" + NUM + r")(?![\d.])", re.I)
SINGLE_RE = re.compile(r"^\s*(" + NUM + r")\s*$")
COUNT_RE = re.compile(r"(?<![\w.])(\d{1,3})\s*X\s+(" + NUM + r")(?:\s+(" + NUM + r"))?(?![\d.])")
LINE_PAIR_RE = re.compile(r"^\s*(?:TYP|MAX|MIN)?\s*(" + NUM + r")\s+(" + NUM + r")\s*$", re.I)


def parse_callouts(text: str) -> list[Candidate]:
    """Unlabelled values printed on drawings."""
    out: list[Candidate] = []
    lines = text.splitlines()
    consumed: set[int] = set()   # lines already used by a stacked triple
    pair_used: set[int] = set()  # lines already used as the lower half of a pair
    for i, line in enumerate(lines):
        used: list[tuple[int, int]] = []

        def free(m: re.Match) -> bool:
            return all(m.end() <= a or m.start() >= b for a, b in used)

        # '22X 0.65' (pitch, repeated 22 times) / '24X 0.30 0.19' (lead width max/min)
        for m in COUNT_RE.finditer(line):
            n, a = int(m.group(1)), _f(m.group(2))
            b = _f(m.group(3)) if m.group(3) else None
            if not 0 < a < 60:
                continue
            if b is not None and b < a and a - b <= max(0.25, 0.3 * a):
                out.append(Candidate(Dim(b, None, a), "pair", m.group(0), count=n))
            else:
                out.append(Candidate(Dim(a, a, a), "single", m.group(0), count=n))
            used.append(m.span())
        if used:
            continue
        # two numbers on one line, larger first: '6.6 6.2' (TI drawings)
        lp = LINE_PAIR_RE.match(line)
        if lp and "." in lp.group(1) and "." in lp.group(2):
            hi, lo = _f(lp.group(1)), _f(lp.group(2))
            if 0 < lo < hi and hi - lo <= max(0.25, 0.25 * hi):
                out.append(Candidate(Dim(lo, None, hi), "pair", line.strip()))
                continue
        for m in TOL_RE.finditer(line):
            c, t = _f(m.group(1)), _f(m.group(2))
            if 0 < c < 60 and t < c:
                out.append(Candidate(Dim(round(c - t, 4), c, round(c + t, 4)), "tol", m.group(0)))
                used.append(m.span())
        for m in RANGE_RE.finditer(line):
            if not free(m):
                continue
            a, b = _f(m.group(1)), _f(m.group(2))
            if 0 <= a < b < 60 and b / max(a, 1e-6) < 1.8 and "°" not in line[m.end():m.end() + 2]:
                out.append(Candidate(Dim(a, None, b), "range", m.group(0)))
                used.append(m.span())
        for m in QUAL_RE.finditer(line):
            if not free(m):
                continue
            v = _f(m.group(1) or m.group(4))
            q = (m.group(2) or m.group(3)).upper()
            if not 0 < v < 60:
                continue
            if q == "MAX":
                out.append(Candidate(Dim(None, None, v), "max", m.group(0)))
            elif q == "MIN":
                out.append(Candidate(Dim(v, None, None), "min", m.group(0)))
            else:
                out.append(Candidate(Dim(v, v, v), "basic" if q == "BSC" else "single", m.group(0)))
            used.append(m.span())
        # a lone number followed by a qualifier on the next line ("1.10" / "MAX")
        sm = SINGLE_RE.match(line)
        if i in consumed:
            continue
        if sm and not used:
            v = _f(sm.group(1))
            nxt = lines[i + 1].strip().upper() if i + 1 < len(lines) else ""
            prv = lines[i - 1].strip() if i > 0 else ""
            if not 0 < v < 60 or "." not in sm.group(1):
                continue
            if nxt in ("MAX", "MIN", "BSC", "TYP", "REF", "NOM"):
                kind = {"MAX": "max", "MIN": "min", "BSC": "basic"}.get(nxt, "single")
                dim = {"max": Dim(None, None, v), "min": Dim(v, None, None)}.get(kind, Dim(v, v, v))
                out.append(Candidate(dim, kind, f"{line.strip()} {nxt}"))
                continue
            # stacked max / nom / min triple (ADI drawings): three descending lone numbers
            n1 = SINGLE_RE.match(lines[i + 1]) if i + 1 < len(lines) else None
            n2 = SINGLE_RE.match(lines[i + 2]) if i + 2 < len(lines) else None
            if n1 and n2 and "." in n1.group(1) and "." in n2.group(1):
                hi, mid, lo = v, _f(n1.group(1)), _f(n2.group(1))
                if hi > mid > lo > 0 and hi - lo <= max(0.25, 0.25 * hi) and abs((hi - mid) - (mid - lo)) <= 0.6 * (hi - lo):
                    out.append(Candidate(Dim(lo, mid, hi), "triple",
                                         f"{line.strip()} / {lines[i + 1].strip()} / {lines[i + 2].strip()}"))
                    consumed.update((i + 1, i + 2))
                    continue
            # stacked max/min pair: larger value first, then smaller (ADI/LTC drawings)
            pm = SINGLE_RE.match(prv) if (i - 1) not in consumed and (i - 1) not in pair_used else None
            if pm and "." in pm.group(1):
                hi, lo = _f(pm.group(1)), v
                if lo < hi and hi - lo <= max(0.25, 0.25 * hi):
                    out.append(Candidate(Dim(lo, None, hi), "pair", f"{prv} / {line.strip()}"))
                    pair_used.add(i)
                    continue
            out.append(Candidate(Dim(v, v, v), "single", line.strip()))
    return out


def _closeness(c: float, ref: float) -> float:
    """0 = identical; grows with relative distance (log ratio), small absolute slack."""
    if ref <= 0 or c <= 0:
        return abs(c - ref) * 10
    return abs(math.log((c + 0.02) / (ref + 0.02)))


KIND_FIT = {
    # how well each callout kind suits a parameter (lower is better)
    "pitch": {"basic": 0.0, "single": 0.15, "table": 0.0, "pair": 0.3},
    "overall_height": {"max": 0.0, "range": 0.1, "tol": 0.15, "pair": 0.1, "triple": 0.1, "table": 0.0},
}


# How far (log ratio) a drawing value may be from the reference and still be used.
WINDOW = {"pitch": 0.02, "body_size_x": 0.08, "body_size_y": 0.08, "overall_size_x": 0.12,
          "overall_size_y": 0.12, "lead_width": 0.3, "lead_len": 0.3, "overall_height": 0.3,
          "body_height": 0.25, "body_pcb_gap": 0.4, "lead_height": 0.35, "EP_size_x": 0.3, "EP_size_y": 0.3}


def plausible(key: str, v: float, family: str, size: dict[str, float]) -> bool:
    """Physical sanity limits, given the (hinted or reference) body size and pitch."""
    bx, by, p = size.get("body_size_x"), size.get("body_size_y"), size.get("pitch")
    small = min(x for x in (bx, by, 99.0) if x)
    if key in ("lead_width",) and p:
        return 0.25 * p <= v <= 0.8 * p
    if family == "no_lead":
        if key == "EP_size_x" and bx:
            return 0.15 * bx <= v <= bx - 0.3
        if key == "EP_size_y" and by:
            return 0.15 * by <= v <= by - 0.3
        if key == "lead_len":
            return 0.15 <= v <= min(0.8, small / 2.5)
        if key == "overall_height":
            return 0.3 <= v <= 1.3
        if key == "body_pcb_gap":
            return 0.0 <= v <= 0.1
        if key == "lead_height":
            return 0.08 <= v <= 0.35
    else:
        if key == "overall_size_x" and bx:
            return bx + 0.4 <= v <= bx + 4.0
        if key == "overall_size_y" and by:
            return by + 0.4 <= v <= by + 4.0
        if key == "lead_len":
            return 0.2 <= v <= 1.6
        if key in ("overall_height", "body_height"):
            return 0.4 <= v <= 4.0
        if key == "body_pcb_gap":
            return 0.0 <= v <= 0.35
        if key == "lead_height":
            return 0.05 <= v <= 0.4
    return True


def count_fit(key: str, count: int, pins: int, quad: bool) -> float:
    """How well an 'NX value' count suits a parameter (lower is better, >0.5 = no)."""
    side = pins // 4 if quad else pins // 2
    if key == "pitch":
        return -0.1 if count in (side - 1, 2 * (side - 1), 4 * (side - 1), pins - 2, pins - 4) else 1.0
    if key in ("lead_width", "lead_len"):
        return -0.08 if count in (pins, pins + 1) else 1.0
    if count in (2, 4):
        return 0.0  # symmetric features: body, EP, overall size
    return 1.0


def assign(candidates: list[Candidate], refs: dict[str, float], family: str,
           quad: bool = False, hints: dict[str, float] | None = None,
           n_pins: int | None = None) -> dict[str, Extracted]:
    """Assign candidates to parameters.

    refs: reference nominal value per parameter (from a similar known package);
    hints: values the user gave (body size, pitch). Hints are final: a datasheet value
    is only used for them when it agrees (it then adds the tolerances).
    """
    hints = hints or {}
    result: dict[str, Extracted] = {}
    table_map = TABLE_MAP["gullwing_quad" if (family == "gullwing" and quad) else family]
    size = {k: hints.get(k, refs.get(k)) for k in ("body_size_x", "body_size_y", "pitch") if hints.get(k, refs.get(k))}

    # 0. hints, enriched with a matching datasheet value
    for key, v in hints.items():
        match = next((c for c in candidates if abs(c.dim.center - v) <= max(0.011, 0.005 * v)
                      and c.kind in ("table", "tol", "range", "pair", "triple", "basic")), None)
        if match:
            result[key] = Extracted(match.dim, "hint", f"given, agrees with {match.text!r}", 0.95)
        else:
            result[key] = Extracted(Dim(v, v, v) if key == "pitch" else Dim(None, v, None), "hint", "given", 0.9)

    # 1. table rows: letters decide, but sanity-check against reference and physics
    for cand in (c for c in candidates if c.kind == "table"):
        key = table_map.get(cand.label or "")
        if not key or key in result:
            continue
        ref = refs.get(key)
        if ref and _closeness(cand.dim.center, ref) > 0.9:
            continue  # letters used differently in this datasheet
        if not plausible(key, cand.dim.center, family, size):
            continue
        result[key] = Extracted(cand.dim, "table", cand.text, 0.9)

    # 2. drawing callouts, greedy by closeness to the reference
    pool = [c for c in candidates if c.kind != "table"]
    used_values = {round(r.value.center, 3) for r in result.values()}
    scored: list[tuple[float, str, int]] = []
    def square_twin(key: str) -> bool:
        """y-dimension of a square feature: copied from x afterwards."""
        if not key.endswith("_y"):
            return False
        twin = key[:-1] + "x"
        return twin in refs and abs(refs[twin] - refs[key]) < 1e-6

    for key in (k for k in refs if k not in result and not square_twin(k)):
        ref = refs[key]
        for idx, cand in enumerate(pool):
            fit = KIND_FIT.get(key, {}).get(cand.kind)
            if key == "pitch" and fit is None:
                continue
            if key == "overall_height" and cand.kind not in KIND_FIT["overall_height"]:
                continue
            if key in HEIGHT_KEYS and key != "overall_height" and cand.kind == "max":
                fit = 0.1
            elif cand.kind in ("max", "min") and key != "overall_height":
                continue
            v = cand.dim.center
            if round(v, 3) in used_values or not plausible(key, v, family, size):
                continue
            if cand.count is not None and n_pins:
                fit = (fit or 0.0) + count_fit(key, cand.count, n_pins, quad)
                if fit > 0.5:
                    continue
            d = _closeness(v, ref)
            if d > WINDOW.get(key, 0.3):
                continue
            bonus = {"tol": -0.05, "range": -0.04, "triple": -0.05, "pair": -0.02, "basic": -0.03}.get(cand.kind, 0.0)
            if key.startswith("EP_size") and cand.kind in ("single", "basic"):
                bonus += 0.06  # bare numbers near an EP are often labels or land-pattern values
            scored.append((d + (fit or 0.0) + bonus, key, idx))
    scored.sort()
    taken: set[int] = set()
    for score, key, idx in scored:
        if key in result or idx in taken:
            continue
        cand = pool[idx]
        conf = max(0.2, 0.8 - 2 * score)
        result[key] = Extracted(cand.dim, "drawing", cand.text, round(conf, 2))
        taken.add(idx)
    # square parts: one callout often serves both sides
    for a, b in (("body_size_x", "body_size_y"), ("EP_size_x", "EP_size_y"), ("overall_size_x", "overall_size_y")):
        for x, y in ((a, b), (b, a)):
            if x in result and y in refs and y not in result and abs(refs[x] - refs[y]) < 1e-6:
                r = result[x]
                result[y] = Extracted(r.value, r.source, r.text + " (square)", r.confidence)
    return result


def adjust_refs(refs: dict[str, float], family: str, hints: dict[str, float]) -> dict[str, float]:
    """Move template reference values to the hinted body size.

    The template may be a slightly different size: overall size and exposed pad scale
    with the body. For no-lead parts the pad is also estimated from geometry
    (body - 2 x lead length - ~0.6 mm clearance) and averaged with the template.
    """
    out = dict(refs)
    for axis in ("x", "y"):
        body_key = f"body_size_{axis}"
        if body_key not in hints or body_key not in refs:
            out.update({k: v for k, v in hints.items()})
            continue
        delta = hints[body_key] - refs[body_key]
        ov = f"overall_size_{axis}"
        if ov in out:
            out[ov] = refs[ov] + delta
        ep = f"EP_size_{axis}"
        if family == "no_lead" and ep in refs:
            geometric = hints[body_key] - 2 * refs.get("lead_len", 0.4) - 0.6
            shifted = refs[ep] + delta
            out[ep] = max(0.3, (geometric + shifted) / 2 if geometric > 0.3 else shifted)
    out.update(hints)
    return out


def extract_dimensions(text: str, refs: dict[str, float], family: str, quad: bool = False,
                       hints: dict[str, float] | None = None, n_pins: int | None = None) -> Extraction:
    """refs: the template's nominal values; hints: values the user gave."""
    refs = adjust_refs(refs, family, hints or {})
    text = clean_text(text)
    table = parse_table_rows(text)
    callouts = parse_callouts(text)
    ex = Extraction(candidates=table + callouts, table_rows=len(table))
    ex.dims = assign(ex.candidates, refs, family, quad, hints, n_pins)
    return ex


BODY_RE = re.compile(r"(?<![\d.])(\d{1,2}(?:\.\d{1,3})?)\s*(?:mm)?\s*[x×X\*]\s*(\d{1,2}(?:\.\d{1,3})?)(?:\s*[x×X\*]\s*\d*\.?\d+)?\s*(mm)?", re.I)
PITCH_WORD_RE = re.compile(r"(?:pitch|\bP)\s*[:=]?\s*(\d?\.\d{1,3})\s*(?:mm)?|(\d?\.\d{1,3})\s*(?:mm)?\s*pitch", re.I)
STD_PITCHES = (0.3, 0.35, 0.4, 0.45, 0.5, 0.635, 0.65, 0.8, 0.95, 1.0, 1.27)


def detect_body_and_pitch(text: str, pins: int | None = None) -> tuple[tuple[float, float] | None, float | None, list[str]]:
    """Guess body size (x, y) and pitch from datasheet text.

    Body: 'A x B mm' patterns (also 'QFN-24 4x4'); pitch: 'pitch 0.5' or the most
    common standard value printed as BSC. Returns (body, pitch, evidence)."""
    from collections import Counter
    text = clean_text(text)
    evidence: list[str] = []
    bodies: Counter[tuple[float, float]] = Counter()
    for m in BODY_RE.finditer(text):
        a, b = float(m.group(1)), float(m.group(2))
        if not (0.8 <= a <= 40 and 0.8 <= b <= 40):
            continue
        ctx = text[max(0, m.start() - 25):m.end() + 5].lower()
        if "°" in ctx or "deg" in ctx:
            continue
        w = 2 if m.group(3) else 1
        if re.search(r"qfn|dfn|son|qfp|soic|ssop|msop|tssop|lga|body|package", ctx):
            w += 1
        wide = text[max(0, m.start() - 160):m.start()].lower()
        if "body size" in wide:
            w += 4
        elif "package size" in wide or "includes pins" in wide:
            w -= 2  # TI 'package size' includes the leads
        bodies[(a, b)] += w
    body = None
    if bodies:
        (a, b), _n = bodies.most_common(1)[0]
        # datasheets write 'D x E' (length x width); KiCad uses x = width across rows
        body = (min(a, b), max(a, b)) if a != b else (a, b)
        evidence.append(f"body {a} x {b} mm seen {_n}x")
    pitches: Counter[float] = Counter()
    for m in PITCH_WORD_RE.finditer(text):
        v = float(m.group(1) or m.group(2))
        if v in STD_PITCHES:
            pitches[v] += 3
    for cand in parse_callouts(text) + parse_table_rows(text):
        if cand.kind in ("basic",) or (cand.kind == "table" and cand.label == "e"):
            v = round(cand.dim.center, 3)
            if v in STD_PITCHES:
                pitches[v] += 2
    pitch = None
    if pitches:
        pitch, n = pitches.most_common(1)[0]
        evidence.append(f"pitch {pitch} mm (score {n})")
    return body, pitch, evidence
