"""Evaluate rule-based pin table extraction against KiCad stock symbols.

Uses the sample in data/processed/pin_eval_sample.jsonl (built by hand from
symbol_pins.jsonl, datasheets fetched with data_pipeline.download_datasheets).
A pin counts as correct when the extracted name matches KiCad's name after
normalisation (overline markup, case, punctuation removed).

    python -m tests.eval_pinextract [--show 5]
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pcbai.pagefind import page_texts  # noqa: E402
from pcbai.pinextract import EP_NAME_RE, extract_pin_table  # noqa: E402

SAMPLE = Path("data/processed/pin_eval_sample.jsonl")
MANIFEST = Path("data/raw/datasheets/manifest.jsonl")


def norm(name: str) -> str:
    name = re.sub(r"~\{([^}]*)\}", r"\1", name)
    return re.sub(r"[^A-Z0-9]", "", name.upper())


def names_match(a: str, b: str) -> bool:
    na, nb = norm(a), norm(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    # 'SS/TR' vs 'SS', 'PA0' vs 'PA0/ADC0': one is a leading part of the other
    sa = {norm(x) for x in re.split(r"[/,]", a)}
    sb = {norm(x) for x in re.split(r"[/,]", b)}
    return bool(sa & sb)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0)
    args = ap.parse_args()
    files = {}
    for line in MANIFEST.open(encoding="utf-8"):
        r = json.loads(line)
        if r["status"] == "ok":
            files[r["url"]] = Path("data/raw/datasheets") / r["file"]
    cache_file = Path("build/page_text_cache.pkl")
    cache: dict = pickle.loads(cache_file.read_bytes()) if cache_file.exists() else {}
    n_cached = len(cache)

    totals = Counter()
    per_part = []
    for line in SAMPLE.open(encoding="utf-8"):
        rec = json.loads(line)
        url = rec["datasheet_urls"][0]
        if url not in files:
            totals["no_pdf"] += 1
            continue
        pdf = files[url]
        if pdf not in cache:
            try:
                cache[pdf] = page_texts(pdf)
            except Exception:  # noqa: BLE001
                cache[pdf] = []
        pages = cache[pdf]
        if not any(p.strip() for p in pages):
            totals["no_text"] += 1
            continue
        truth = {p["number"]: p for p in rec["pins"]}
        numbered = [n for n in truth if n.isdigit()]
        has_ep = any(EP_NAME_RE.match(p["name"]) or p["name"].upper() in ("EP", "PAD") for p in rec["pins"])
        # the footprint tells us the pin count; the exposed pad is the highest number
        expected = len(numbered) - (1 if has_ep else 0)
        table = extract_pin_table(pages, expected_pins=expected, has_ep=has_ep)
        got = {p.number: p for p in table.pins}
        ok = sum(1 for n, p in truth.items() if n in got and names_match(got[n].name, p["name"]))
        found = sum(1 for n in truth if n in got)
        type_ok = sum(1 for n, p in truth.items() if n in got and names_match(got[n].name, p["name"])
                      and not got[n].inferred_type and got[n].type == p["type"])
        totals["parts"] += 1
        totals["pins"] += len(truth)
        totals["found"] += found
        totals["correct"] += ok
        totals["type_given_ok"] += type_ok
        totals["perfect"] += ok == len(truth)
        totals["usable"] += ok >= 0.8 * len(truth)
        per_part.append((ok / len(truth), rec["id"], table, truth))

    if len(cache) != n_cached:
        cache_file.parent.mkdir(exist_ok=True)
        cache_file.write_bytes(pickle.dumps(cache))
    t = totals
    print(f"parts: {t['parts']} (no pdf {t['no_pdf']}, no text {t['no_text']})")
    if t["parts"]:
        print(f"pins found {t['found'] / t['pins']:.0%}, names right {t['correct'] / t['pins']:.0%}, "
              f"precision {t['correct'] / max(t['found'], 1):.0%}")
        print(f"parts with every pin right: {t['perfect']}/{t['parts']}; with >=80% right: {t['usable']}/{t['parts']}")
    for score, rid, table, truth in sorted(per_part, key=lambda x: x[0])[: args.show]:
        print(f"\n{rid}: {score:.0%} (page {table.page}) {table.notes[:2]}")
        for n in sorted(truth, key=lambda x: (len(x), x))[:12]:
            g = next((p for p in table.pins if p.number == n), None)
            print(f"   {n:>4} want {truth[n]['name']:<14} got {g.name if g else '-':<14} {'' if g and names_match(g.name, truth[n]['name']) else '<--'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
