"""Find the package-drawing page(s) in a datasheet PDF.

Scores every page on signals that package outline / land pattern pages share:
section titles ("package outline", "land pattern"), drawing vocabulary
("seating plane", "bottom view"), dimension tables (MIN/NOM/MAX, many small
decimals), a mention of the package itself, and position (drawings sit near
the end). Pure text heuristics: fast, no model, and a baseline for the trained
page classifier later.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

TITLE_TERMS = {
    "package outline": 6.0, "package dimension": 6.0, "package drawing": 6.0,
    "mechanical data": 5.0, "mechanical drawing": 5.0, "outline dimension": 5.0,
    "package information": 3.0, "physical dimension": 5.0, "case outline": 5.0,
    "land pattern": 5.0, "recommended footprint": 5.0, "recommended land": 5.0,
    "example board layout": 5.0, "soldering footprint": 4.0, "pcb layout": 1.5,
    "solder mask": 1.5, "stencil": 2.0, "package marking": -1.0,
}
DRAWING_TERMS = {
    "seating plane": 3.0, "coplanarity": 3.0, "bottom view": 2.0, "top view": 1.0,
    "side view": 2.0, "end view": 1.5, "pin 1": 1.0, "pin #1": 1.0, "index area": 2.0,
    "exposed pad": 1.5, "thermal pad": 1.0, "terminal": 0.5, "jedec": 2.0, "mo-": 1.5,
    "dimensions in mm": 3.0, "dimensions are in millimeters": 3.0, "millimeters": 1.5,
    "controlling dimension": 3.0, "not to scale": 1.0, "dim": 0.3,
}
NEGATIVE_TERMS = {
    "electrical characteristics": -3.0, "absolute maximum": -3.0, "typical application": -2.0,
    "ordering information": -1.5, "revision history": -2.0, "register": -1.0,
    "functional description": -2.0, "table of contents": -4.0,
}
# Package family words; used to tell "our" package page from another package's page
# in datasheets that cover several packages (e.g. LQFP64 + UFBGA144 + WLCSP).
PACKAGE_WORDS = (
    "lqfp", "tqfp", "vqfp", "qfp", "vqfn", "wqfn", "uqfn", "xqfn", "qfn", "udfn", "wdfn", "dfn",
    "vson", "wson", "uson", "xson", "son", "htssop", "tssop", "msop", "vssop", "ssop", "soic",
    "sop", "sot", "sc-70", "ufbga", "tfbga", "lfbga", "vfbga", "fbga", "bga", "wlcsp", "dsbga",
    "csp", "lga", "plcc", "dip", "to-220", "to-263", "dpak",
)
PACKAGE_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in PACKAGE_WORDS) + r")[\s-]?(\d{1,4})?\b")

DECIMAL_RE = re.compile(r"(?<![\d.])\d{0,2}\.\d{2,3}(?![\d.])")
MINMAX_RE = re.compile(r"\bmin\b.{0,40}\bnom\b|\bmin\b.{0,40}\bmax\b", re.S)


@dataclass
class PageScore:
    page: int          # 1-based
    score: float
    reasons: list[str] = field(default_factory=list)


@dataclass
class PackageHint:
    """What we know about the package we are looking for (all optional)."""
    device_type: str | None = None     # e.g. "QFN", "SOIC"
    pin_count: int | None = None
    body_x: float | None = None
    body_y: float | None = None
    pitch: float | None = None


def page_texts(pdf: Path, max_pages: int = 400) -> list[str]:
    """Text of every page, original case (JEDEC letters E / e and pin names need it)."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf))
    texts: list[str] = []
    for i, page in enumerate(reader.pages):
        if i >= max_pages:
            break
        try:
            texts.append(page.extract_text() or "")
        except Exception as exc:  # old datasheets often have broken pages
            print(f"warn: {pdf.name} p.{i + 1}: {exc}", file=sys.stderr)
            texts.append("")
    return texts


def _fmt(value: float) -> list[str]:
    """Ways a dimension shows up in text: 5, 5.0, 5.00, 0.5, .50."""
    out = {f"{value:g}", f"{value:.1f}", f"{value:.2f}"}
    if 0 < value < 1:
        out.add(f"{value:.2f}"[1:])
    return sorted(out)


def score_page(text: str, index: int, n_pages: int, hint: PackageHint) -> PageScore:
    text = text.lower()
    score = 0.0
    reasons: list[str] = []
    if len(text.strip()) < 20:
        return PageScore(index + 1, -5.0, ["no text (scanned or drawing-only page)"])

    for table, cap in ((TITLE_TERMS, 12.0), (DRAWING_TERMS, 10.0), (NEGATIVE_TERMS, -8.0)):
        part = 0.0
        for term, weight in table.items():
            if term in text:
                part += weight
                reasons.append(term)
        score += max(part, cap) if cap < 0 else min(part, cap)

    tokens = max(len(text.split()), 1)
    decimals = len(DECIMAL_RE.findall(text))
    density = decimals / tokens
    score += min(density * 25.0, 6.0)
    if decimals >= 15:
        reasons.append(f"{decimals} decimals")
    if MINMAX_RE.search(text):
        score += 3.0
        reasons.append("min/nom/max table")

    if hint.device_type:
        ours = hint.device_type.lower()
        mentions = PACKAGE_RE.findall(text)
        ours_hits = [(w, n) for w, n in mentions if w in ours or ours in w]
        if ours_hits:
            score += 2.0
            reasons.append(hint.device_type)
            if hint.pin_count and (
                any(n == str(hint.pin_count) for _, n in ours_hits)
                or re.search(rf"\b{hint.pin_count}[\s-]*(?:pin|lead|ld|ball|bump|terminal|contact)", text)
            ):
                score += 4.0
                reasons.append(f"{hint.device_type} {hint.pin_count} pins")
        elif mentions:
            score -= 4.0
            reasons.append("other package: " + "".join(mentions[0]))
    found_dims = 0
    for value in (hint.body_x, hint.body_y, hint.pitch):
        if value and any(re.search(rf"(?<![\d.]){re.escape(f)}(?![\d])", text) for f in _fmt(value)):
            found_dims += 1
    if found_dims:
        score += 1.5 * found_dims
        reasons.append(f"{found_dims} expected dims")

    if n_pages > 3:
        score += 2.0 * (index / (n_pages - 1))  # drawings usually near the end
    return PageScore(index + 1, round(score, 2), reasons)


def rank_pages(pdf: Path, hint: PackageHint | None = None,
               texts: list[str] | None = None) -> list[PageScore]:
    """Return pages sorted best-first."""
    hint = hint or PackageHint()
    texts = texts if texts is not None else page_texts(pdf)
    scores = [score_page(t, i, len(texts), hint) for i, t in enumerate(texts)]
    return sorted(scores, key=lambda s: s.score, reverse=True)
