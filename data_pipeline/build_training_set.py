"""Build model A's fine-tuning set: datasheet page text -> dimensions / pin table JSON.

Two tasks, two sources each:

- **real**: pages of the downloaded datasheets, labelled with KiCad's values. A page is used
  only if the label is *on the page*: for dimensions, at least 3 values (one of them a body size)
  must appear in the text, and only the values that appear are in the answer; for pins, at least
  80% of the pin names must appear. The model is never taught to answer what the page does not say.
- **synthetic**: dimension tables and pin tables rendered from KiCad's data in the layouts
  datasheets use (JEDEC letter tables, mm/inch columns, drawing callouts, TI/ST/Microchip style
  pin tables), so the model sees far more layouts than the real pages give.

Splits are by datasheet: validation and test hold only real pages, the pin-table evaluation
sample (data/processed/pin_eval_sample.jsonl) is always test, and nothing synthetic is made from
a package or symbol whose datasheet is in validation or test.

    python -m data_pipeline.build_training_set            # -> data/training/{train,val,test}.jsonl

The output contains datasheet text (manufacturers' copyright) and labels derived from GPL /
CC-BY-SA data: keep it private (a private Kaggle dataset is fine), never publish it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pcbai.llm import dims_answer, dims_messages, pins_answer, pins_messages  # noqa: E402
from pcbai.packages import DIM_KEYS, signal_pins  # noqa: E402
from pcbai.pagefind import PackageHint, page_texts, rank_pages  # noqa: E402
from pcbai.pinextract import expand_numbers, page_score  # noqa: E402

DS_DIR = Path("data/raw/datasheets")
CACHE = Path("build/page_text_cache.pkl")
NUM_RE = re.compile(r"(?<![\d.])(\d*\.\d+|\d+)(?![\d.])")


# ----------------------------------------------------------------------------- helpers

def split_of(key: str, val: float = 0.1, test: float = 0.1) -> str:
    h = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test else "val" if h < test + val else "train"


def kicad_pin_name(name: str) -> str:
    """'~{RESET}' -> 'RESET', 'V_{DD}' -> 'VDD', '{slash}' -> '/'."""
    name = name.replace("{slash}", "/").replace("{dblquote}", '"')
    name = re.sub(r"[~_^]\{([^}]*)\}", r"\1", name)
    return name.replace("~", "").strip()


def natural(num: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", num)]


def page_numbers(text: str) -> set[float]:
    return {round(float(m), 4) for m in NUM_RE.findall(text) if m not in (".",)}


def load_cache() -> dict:
    return pickle.loads(CACHE.read_bytes()) if CACHE.exists() else {}


def texts_for(pdf: Path, cache: dict) -> list[str]:
    if pdf not in cache:
        try:
            cache[pdf] = page_texts(pdf)
        except Exception:  # noqa: BLE001 - broken PDFs are common
            cache[pdf] = []
    return cache[pdf]


def downloaded() -> dict[str, Path]:
    files = {}
    for line in (DS_DIR / "manifest.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r["status"] == "ok":
            files[r["url"]] = DS_DIR / r["file"]
    return files


def sample(task: str, source: str, ident: str, messages: list[dict], answer: str) -> dict:
    return {"task": task, "source": source, "id": ident,
            "messages": messages + [{"role": "assistant", "content": answer}]}


# ----------------------------------------------------------------------------- dimensions

def dims_keys(rec: dict) -> list[str]:
    return DIM_KEYS.get(rec.get("family", ""), [])


def is_quad(rec: dict) -> bool:
    return bool(rec.get("num_pins_x")) and bool(rec.get("num_pins_y"))


def ground_dims(rec: dict, text: str) -> tuple[str, dict[str, list], int] | None:
    """Values of the record found on the page, in the page's units. -> (units, values, n_keys)"""
    nums = page_numbers(text)
    best = None
    for units, scale, tol in (("mm", 1.0, 0.0051), ("inch", 1 / 25.4, 0.00051)):
        found: dict[str, list] = {}
        strong = False
        for key in dims_keys(rec):
            d = rec["dimensions_mm"].get(key)
            if not d:
                continue
            vals = [d.get("min"), d.get("nom"), d.get("max")]
            if vals[0] is not None and vals[0] == vals[1] == vals[2]:
                vals = [None, vals[1], None]
            out = []
            for v in vals:
                if v is None:
                    out.append(None)
                    continue
                pv = v * scale
                hit = next((n for n in nums if abs(n - pv) <= tol), None)
                out.append(hit)
            if any(x is not None for x in out):
                found[key] = out
                if key.startswith(("body_size", "overall_size")) and max(x for x in out if x is not None) * (25.4 if units == "inch" else 1) >= 1.0:
                    strong = True
        if strong and len(found) >= 3 and (best is None or len(found) > best[2]):
            best = (units, found, len(found))
    return best


def real_dims(files: dict[str, Path], cache: dict, recs: list[dict]) -> list[tuple[str, dict]]:
    out = []
    for rec in recs:
        if not rec.get("device_type") or rec.get("family") not in ("gullwing", "no_lead"):
            continue
        url = next((u for u in rec["datasheet_urls"] if u in files), None)
        if not url:
            continue
        pdf = files[url]
        texts = texts_for(pdf, cache)
        if not texts:
            continue
        pins = signal_pins(rec) or None
        hint = PackageHint(device_type=rec["device_type"], pin_count=pins)
        cands = [s.page for s in rank_pages(pdf, hint, texts)[:5]]
        cands += [r["page"] for r in rec["datasheet_refs"] if r["url"] == url and r["page"]]
        best = None
        for page in dict.fromkeys(cands):
            if not 1 <= page <= len(texts):
                continue
            g = ground_dims(rec, texts[page - 1])
            if g and (best is None or g[2] > best[1][2]):
                best = (page, g)
        if best is None:
            continue
        page, (units, values, _n) = best
        msgs = dims_messages(texts[page - 1], rec["device_type"], pins, dims_keys(rec))
        out.append((pdf.stem, sample("dims", "real", f"{rec['id']}@{pdf.stem}:{page}", msgs,
                                     dims_answer(units, values))))
    return out


# letters per family, inverse of dimextract.TABLE_MAP (first letter wins)
LETTERS = {
    "gullwing": {"overall_height": ["A"], "body_pcb_gap": ["A1"], "body_height": ["A2"], "lead_width": ["b", "bp"],
                 "lead_height": ["c"], "body_size_y": ["D"], "overall_size_x": ["E", "HE"], "body_size_x": ["E1", "E"],
                 "pitch": ["e"], "lead_len": ["L", "Lp"]},
    "gullwing_quad": {"overall_height": ["A"], "body_pcb_gap": ["A1"], "body_height": ["A2"], "lead_width": ["b"],
                      "lead_height": ["c"], "overall_size_y": ["D", "HD"], "body_size_y": ["D1"],
                      "overall_size_x": ["E", "HE"], "body_size_x": ["E1"], "pitch": ["e"], "lead_len": ["L"]},
    "no_lead": {"overall_height": ["A"], "body_pcb_gap": ["A1"], "lead_height": ["A3", "c"], "lead_width": ["b"],
                "body_size_y": ["D"], "body_size_x": ["E"], "EP_size_y": ["D2", "Dh"], "EP_size_x": ["E2", "Eh"],
                "pitch": ["e"], "lead_len": ["L"]},
}
DISTRACTORS = [("L1", "1.00 REF"), ("θ", "0° 8°"), ("aaa", "0.10"), ("bbb", "0.10"), ("ccc", "0.08"),
               ("ddd", "0.05"), ("k", "0.20 - -"), ("R", "0.08 - -"), ("N", "{pins}"), ("ND", "{half}")]
HEADERS = ["PACKAGE OUTLINE", "MECHANICAL DATA", "Package Information", "PACKAGE DIMENSIONS",
           "Physical Dimensions", "PACKAGE OUTLINE DRAWING", "Mechanical Drawing", "Package Outline Dimensions"]
FOOTERS = ["www.example-semi.com", "Rev. B", "Page {p} of {n}", "Copyright © Semiconductor Inc.",
           "Submit Documentation Feedback", "Document Number: 001-{p}"]
NOTES = ["NOTES:", "1. All linear dimensions are in {units}.", "2. Dimensioning and tolerancing per ASME Y14.5M.",
         "3. Dimensions D and E1 do not include mold flash or protrusions.", "4. Reference JEDEC registration {jedec}.",
         "5. This drawing is subject to change without notice.", "6. The package thermal pad must be soldered."]


def fmt_num(v: float, units: str, rng: random.Random) -> str:
    if units == "inch":
        s = f"{v:.3f}"
        return s[1:] if s.startswith("0.") and rng.random() < 0.5 else s
    s = f"{v:.2f}" if rng.random() < 0.85 else f"{v:.3f}"
    return s


def synth_dims(rec: dict, rng: random.Random) -> dict | None:
    fam, quad = rec["family"], is_quad(rec)
    letters = LETTERS["gullwing_quad" if fam == "gullwing" and quad else fam]
    keys = dims_keys(rec)
    present = [k for k in keys if rec["dimensions_mm"].get(k) and k in letters]
    if len(present) < 3:
        return None
    units = rng.choices(["mm", "inch", "both"], [0.7, 0.12, 0.18])[0]
    tunits = "inch" if units == "inch" else "mm"
    scale = 1 / 25.4 if tunits == "inch" else 1.0
    pins = signal_pins(rec) or None
    style = rng.choices(["table", "callout"], [0.75, 0.25])[0]
    lines: list[str] = []
    title = f"{rec['device_type']}-{pins}" if pins else rec["device_type"]
    lines.append(rng.choice(HEADERS))
    lines.append(f"{title} {rng.choice(['PLASTIC PACKAGE', 'Package', '', 'LEADFRAME'])}".strip())
    answer: dict[str, list] = {}
    rows = []
    scheme = rng.randint(0, 1)      # E/E1 or HE/E, D2/E2 or Dh/Eh, ... one consistent set per page
    for k in present:
        d = rec["dimensions_mm"][k]
        vals = [d.get("min"), d.get("nom"), d.get("max")]
        if vals[0] is not None and vals[0] == vals[1] == vals[2]:
            vals = [None, vals[1], None]
        if style == "table" and rng.random() < 0.25 and vals[0] is not None and vals[2] is not None and vals[1] is not None:
            vals[1] = None          # many tables give only min and max
        shown = [None if v is None else round(v * scale, 3 if tunits == "inch" else 2) for v in vals]
        answer[k] = shown
        rows.append((letters[k][min(scheme, len(letters[k]) - 1)], k, shown, vals))
    if style == "table":
        if rng.random() < 0.3:
            rng.shuffle(rows)
        else:
            rows.sort(key=lambda r: r[0])
        if units == "both":
            lines.append("SYMBOL MILLIMETERS INCHES")
            lines.append("MIN NOM MAX MIN NOM MAX")
        else:
            lines.append(rng.choice(["DIM MIN NOM MAX", "SYMBOL MIN NOM MAX", "Symbol Min Nom Max",
                                     "REF. MIN. NOM. MAX.", "Dimensions in " + ("Millimeters" if tunits == "mm" else "Inches")]))
            if lines[-1].startswith("Dimensions"):
                lines.append("Symbol Min Nom Max")
        extra = rng.sample(DISTRACTORS, k=rng.randint(0, 4))
        for letter, k, shown, raw in rows:
            if k == "pitch" and shown[1] is not None and shown[0] is None:
                cells = [f"{fmt_num(shown[1], tunits, rng)} BSC"]
                if units == "both":
                    cells.append(f"{fmt_num(raw[1] / 25.4, 'inch', rng)} BSC")
            else:
                cells = [("-" if v is None else fmt_num(v, tunits, rng)) for v in shown]
                if units == "both":
                    cells += [("-" if v is None else fmt_num(v / 25.4, "inch", rng)) for v in raw]
            if rng.random() < 0.08:      # pypdf sometimes breaks a row
                lines.append(letter)
                lines.append(" ".join(cells))
            else:
                lines.append(f"{letter} {' '.join(cells)}")
        for letter, val in extra:
            lines.insert(rng.randint(3, len(lines)), f"{letter} {val.format(pins=pins or 8, half=(pins or 8) // 4)}")
    else:  # callouts scattered over the drawing, with the hint letters sometimes next to them
        for letter, k, shown, raw in rows:
            lo, nom, hi = shown
            if nom is not None and lo is None and hi is None:
                txt = f"{fmt_num(nom, tunits, rng)} {'BSC' if k == 'pitch' else rng.choice(['', 'TYP', 'REF'])}".strip()
            elif nom is not None and lo is not None and hi is not None and abs((hi - nom) - (nom - lo)) < 1e-6:
                txt = f"{fmt_num(nom, tunits, rng)}±{fmt_num(hi - nom, tunits, rng)}"
            elif lo is not None and hi is not None:
                txt = rng.choice([f"{fmt_num(lo, tunits, rng)}-{fmt_num(hi, tunits, rng)}",
                                  f"{fmt_num(hi, tunits, rng)}\n{fmt_num(lo, tunits, rng)}"])
            elif hi is not None:
                txt = f"{fmt_num(hi, tunits, rng)} MAX"
            else:
                txt = " ".join(fmt_num(v, tunits, rng) for v in shown if v is not None)
            if rng.random() < 0.5:
                txt = f"{letter} {txt}"
            lines.append(txt)
        body = lines[2:]
        rng.shuffle(body)
        lines = lines[:2] + body + [rng.choice(["PIN 1 INDEX AREA", "SEATING PLANE", "TOP VIEW", "SIDE VIEW",
                                                "BOTTOM VIEW", "DETAIL A"]) for _ in range(rng.randint(1, 4))]
    lines += [n.format(units="millimeters" if tunits == "mm" else "inches", jedec=rng.choice(["MO-220", "MS-012", "MO-153", "MS-026"]))
              for n in NOTES[: rng.randint(0, len(NOTES))]]
    lines.append(rng.choice(FOOTERS).format(p=rng.randint(10, 60), n=rng.randint(60, 90)))
    hint_type = rec["device_type"] if rng.random() < 0.9 else None
    msgs = dims_messages("\n".join(lines), hint_type, pins if rng.random() < 0.9 else None, keys)
    return sample("dims", "synthetic", f"{rec['id']}#{rng.random():.6f}", msgs, dims_answer(tunits, answer))


# ----------------------------------------------------------------------------- pins

def symbol_pins_clean(rec: dict) -> list[tuple[str, str]]:
    seen = {}
    for p in rec["pins"]:
        num = p["number"].strip()
        if num and num not in seen:
            seen[num] = kicad_pin_name(p["name"])
    return sorted(seen.items(), key=lambda t: natural(t[0]))


def ground_pins(pins: list[tuple[str, str]], text: str) -> float:
    """Share of the pin names that appear in the text as whole tokens."""
    named = {nm for _n, nm in pins if nm and nm not in ("~", "NC")}
    if not named:
        return 0.0

    def on_page(nm: str) -> bool:
        return any(re.search(r"(?<![A-Za-z0-9_])" + re.escape(v) + r"(?![A-Za-z0-9_])", text)
                   for v in (nm, nm.replace("/", "")))
    hits = {nm for nm in named if on_page(nm)}
    return sum(1 for _n, nm in pins if nm in hits) / sum(1 for _n, nm in pins if nm in named)


def real_pins(files: dict[str, Path], cache: dict, recs: list[dict]) -> list[tuple[str, dict]]:
    out = []
    for rec in recs:
        url = rec["datasheet_urls"][0] if rec["datasheet_urls"] else None
        if url not in files:
            continue
        pdf = files[url]
        texts = texts_for(pdf, cache)
        if not texts:
            continue
        pins = symbol_pins_clean(rec)
        if not 3 <= len(pins) <= 100:
            continue
        ranked = sorted(range(len(texts)), key=lambda i: page_score(texts[i]), reverse=True)[:6]
        best = None
        for i in ranked:
            text = texts[i]
            if i + 1 < len(texts) and page_score(texts[i + 1]) > 0:   # tables run over onto the next page
                text = text + "\n" + texts[i + 1]
            g = ground_pins(pins, text)
            if best is None or g > best[0]:
                best = (g, i, text)
        if best is None or best[0] < 0.8:
            continue
        _g, i, text = best
        msgs = pins_messages(text, rec["name"], len(pins), None)
        out.append((pdf.stem, sample("pins", "real", f"{rec['id']}@{pdf.stem}:{i + 1}", msgs, pins_answer(pins))))
    return out


TYPE_WORDS = {
    "input": ["I", "Input", "IN", "DI"], "output": ["O", "Output", "OUT", "DO"], "bidirectional": ["I/O", "IO", "Bidirectional"],
    "tri_state": ["O", "Output", "3-state"], "passive": ["—", "P", "A", "Analog"], "power_in": ["P", "Power", "PWR", "S", "Supply"],
    "power_out": ["P", "O", "Power"], "open_collector": ["OD", "O", "Open drain"], "open_emitter": ["O"],
    "unspecified": ["—", "-", ""], "no_connect": ["NC", "—", "-"], "free": ["—"],
}


def describe(name: str, ptype: str, rng: random.Random) -> str:
    n = name.upper()
    if n in ("GND", "VSS", "AGND", "DGND", "PGND", "EP", "PAD"):
        return rng.choice(["Ground.", "Ground", "Ground reference", "Exposed pad, connect to GND"])
    if n.startswith(("VDD", "VCC", "VIN", "AVDD", "DVDD", "VBAT", "V+")):
        return rng.choice(["Supply voltage", "Power supply input", "Positive supply. Decouple with 100 nF to GND.",
                           "Input supply voltage"])
    if n in ("NC", "DNC", "N/C"):
        return rng.choice(["No connect", "Not connected", "Do not connect", "No internal connection"])
    base = {"input": ["Input", "Digital input", "Logic input"], "output": ["Output", "Digital output", "Push-pull output"],
            "bidirectional": ["Bidirectional I/O", "Data input/output", "Serial data"], "open_collector": ["Open-drain output"],
            "passive": ["Analog pin", "Connect external capacitor", "Feedback input"]}.get(ptype, ["Function pin"])
    return rng.choice(base) + rng.choice(["", ".", f" ({n.lower()})", ". See Section 8.3."])


def synth_pins(rec: dict, rng: random.Random) -> dict | None:
    pins = symbol_pins_clean(rec)
    if not 3 <= len(pins) <= 100 or any(not nm for _n, nm in pins):
        return None
    types = {}
    for p in rec["pins"]:
        types.setdefault(p["number"].strip(), p["type"])
    style = rng.choice(["ti", "num_first", "num_first", "grouped", "two_col"])
    lines = [rng.choice(["Pin Configuration and Functions", "PIN FUNCTIONS", "Pin Descriptions", "PIN DESCRIPTION",
                         "Table 2. Pin Function Descriptions", "Pinout and Pin Description"])]
    if rng.random() < 0.5:
        lines.append(f"{rec['name']} {rng.choice(['Pin Functions', 'Terminal Functions', ''])}".strip())
    by_name: dict[str, list[str]] = {}
    for num, nm in pins:
        by_name.setdefault(nm, []).append(num)
    if style == "ti":
        lines.append(rng.choice(["PIN I/O DESCRIPTION", "TERMINAL TYPE DESCRIPTION"]))
        lines.append(rng.choice(["NAME NO.", "NAME NUMBER", "NAME PIN"]))
        order = sorted(by_name, key=lambda nm: (nm.lower(),)) if rng.random() < 0.6 else list(by_name)
        for nm in order:
            nums = by_name[nm]
            numtxt = ", ".join(nums) if rng.random() < 0.7 or len(nums) < 3 else f"{nums[0]}-{nums[-1]}" if all(n.isdigit() for n in nums) and int(nums[-1]) - int(nums[0]) == len(nums) - 1 else ", ".join(nums)
            t = rng.choice(TYPE_WORDS.get(types.get(nums[0], "unspecified"), ["—"]))
            lines.append(f"{nm} {numtxt} {t} {describe(nm, types.get(nums[0], ''), rng)}".replace("  ", " "))
    elif style == "grouped":
        lines.append(rng.choice(["Pin No. Pin Name Description", "PIN NUMBER NAME FUNCTION", "Pin Symbol Description"]))
        for nm, nums in by_name.items():
            if len(nums) > 1 and all(n.isdigit() for n in nums) and int(nums[-1]) - int(nums[0]) == len(nums) - 1:
                numtxt = f"{nums[0]}{rng.choice(['-', ' to ', '–'])}{nums[-1]}" if rng.random() < 0.6 else ", ".join(nums)
            else:
                numtxt = ", ".join(nums)
            lines.append(f"{numtxt} {nm} {describe(nm, types.get(nums[0], ''), rng)}")
    elif style == "two_col":
        lines.append(rng.choice(["Pin Name Pin Name", "No. Name No. Name"]))
        half = (len(pins) + 1) // 2
        for a, b in zip(pins[:half], pins[half:] + [("", "")] * (2 * half - len(pins))):
            lines.append(f"{a[0]} {a[1]} {b[0]} {b[1]}".strip())
    else:
        lines.append(rng.choice(["Pin Name Type Description", "PIN NAME TYPE(1) DESCRIPTION", "No. Symbol I/O Function",
                                 "Pin # Pin Name Function"]))
        for num, nm in pins:
            t = rng.choice(TYPE_WORDS.get(types.get(num, "unspecified"), ["—"]))
            lines.append(f"{num} {nm} {t} {describe(nm, types.get(num, ''), rng)}".replace("  ", " "))
    if rng.random() < 0.5:
        lines.append(rng.choice(["(1) I = Input, O = Output, P = Power, G = Ground", "NOTE: Connect the exposed pad to GND.",
                                 "Table continued on next page", "Copyright © 2021, Semiconductor Inc."]))
    msgs = pins_messages("\n".join(lines), rec["name"] if rng.random() < 0.8 else None,
                         len(pins) if rng.random() < 0.8 else None, None)
    return sample("pins", "synthetic", f"{rec['id']}#{rng.random():.6f}", msgs, pins_answer(pins))


# ----------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("data/training"))
    ap.add_argument("--synthetic-dims", type=int, default=3, help="synthetic variants per package (default 3)")
    ap.add_argument("--synthetic-pins", type=int, default=4000, help="synthetic pin tables (default 4000)")
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args(argv)
    rng = random.Random(args.seed)

    files = downloaded()
    cache = load_cache()
    n_cached = len(cache)
    fp_recs = [json.loads(line) for line in Path("data/processed/footprint_params.jsonl").open(encoding="utf-8")]
    eval_pins = [json.loads(line) for line in Path("data/processed/pin_eval_sample.jsonl").open(encoding="utf-8")]
    train_pins_path = Path("data/processed/pin_train_sample.jsonl")
    train_pins = [json.loads(line) for line in train_pins_path.open(encoding="utf-8")] if train_pins_path.exists() else []
    eval_urls = {u for r in eval_pins for u in r["datasheet_urls"]}

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    held: set[str] = set()                       # datasheet keys in val/test

    print("real dimension pages ...", file=sys.stderr)
    for key, s in real_dims(files, cache, fp_recs):
        sp = split_of(key)
        splits[sp].append(s)
        if sp != "train":
            held.add(key)
    print("real pin tables ...", file=sys.stderr)
    for key, s in real_pins(files, cache, eval_pins):
        splits["test"].append(s)
        held.add(key)
    for key, s in real_pins(files, cache, train_pins):
        sp = split_of(key)
        splits[sp].append(s)
        if sp != "train":
            held.add(key)
    if len(cache) != n_cached:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_bytes(pickle.dumps(cache))

    url_key = {u: p.stem for u, p in files.items()}
    print("synthetic ...", file=sys.stderr)
    for rec in fp_recs:
        if not rec.get("device_type") or rec.get("family") not in ("gullwing", "no_lead"):
            continue
        if any(url_key.get(u) in held for u in rec["datasheet_urls"]):
            continue
        for _ in range(args.synthetic_dims):
            s = synth_dims(rec, rng)
            if s:
                splits["train"].append(s)
    sym = [json.loads(line) for line in Path("data/processed/symbol_pins.jsonl").open(encoding="utf-8")]
    rng.shuffle(sym)
    made = 0
    per_lib: Counter[str] = Counter()
    for rec in sym:
        if made >= args.synthetic_pins:
            break
        urls = set(rec["datasheet_urls"])
        if urls & eval_urls or any(url_key.get(u) in held for u in urls) or per_lib[rec["library"]] >= 80:
            continue
        s = synth_pins(rec, rng)
        if s:
            splits["train"].append(s)
            per_lib[rec["library"]] += 1
            made += 1

    args.out.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        rng.shuffle(items)
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for s in items:
                fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    stats = {name: dict(Counter(f"{s['task']}/{s['source']}" for s in items)) for name, items in splits.items()}
    chars = [sum(len(m["content"]) for m in s["messages"]) for items in splits.values() for s in items]
    stats["longest_chars"] = max(chars) if chars else 0
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1))
    (args.out / "README.md").write_text(
        "# model A training set (private)\n\nBuilt by `python -m data_pipeline.build_training_set`.\n"
        "Contains datasheet text (manufacturers' copyright) and labels derived from KiCad data "
        "(GPL-3.0 / CC-BY-SA-4.0). For private training only: do not publish or share this folder.\n\n"
        f"```\n{json.dumps(stats, indent=1)}\n```\n")
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
