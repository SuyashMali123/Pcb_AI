"""Evaluate rule-based dimension extraction against the dataset's known dimensions.

For every gull-wing / no-lead package whose datasheet was downloaded, read the drawing
page, extract dimensions with a template chosen *without* that package (and without
packages from the same datasheet), and compare with KiCad's values. Also reports the
"template only" baseline, i.e. what you would get without reading the datasheet.

    python -m tests.eval_dimextract [--hints type,pins|type,pins,body,pitch] [--show 5]
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pcbai.dimextract import adjust_refs, detect_body_and_pitch, extract_dimensions  # noqa: E402
from pcbai.packages import DIM_KEYS, match_template, PackageError, choose_template, family_for, load_dataset, nominal, signal_pins  # noqa: E402
from pcbai.pagefind import page_texts  # noqa: E402

MANIFEST = Path("data/raw/datasheets/manifest.jsonl")
CRITICAL = ("pitch", "body_size_x", "body_size_y", "overall_size_x", "lead_width", "lead_len", "EP_size_x", "EP_size_y")


def close(value: float, truth: float) -> bool:
    return abs(value - truth) <= max(0.03, 0.03 * truth)


def matches(dim, rec: dict, key: str) -> bool:
    """A max-only value (e.g. '1.10 MAX') is compared with the true maximum."""
    t = rec["dimensions_mm"][key]
    if dim.nom is None and dim.min is None and dim.max is not None and t.get("max") is not None:
        return close(dim.max, t["max"])
    return close(dim.center, nominal(rec, key))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hints", default="type,pins")
    ap.add_argument("--show", type=int, default=0, help="print N worst cases")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    use = set(args.hints.split(","))

    files = {}
    for line in MANIFEST.open(encoding="utf-8"):
        r = json.loads(line)
        if r["status"] == "ok":
            files[r["url"]] = Path("data/raw/datasheets") / r["file"]
    data = load_dataset()

    stats = defaultdict(Counter)  # key -> counts
    cases = 0
    skipped = Counter()
    worst = []
    cache_file = Path("build/page_text_cache.pkl")
    text_cache: dict[Path, list[str]] = pickle.loads(cache_file.read_bytes()) if cache_file.exists() else {}
    n_cached = len(text_cache)
    for rec in data:
        if rec["family"] not in ("gullwing", "no_lead") or not rec.get("device_type"):
            continue
        url = next((u for u in rec["datasheet_urls"] if u in files), None)
        if not url:
            skipped["no_pdf"] += 1
            continue
        pdf = files[url]
        if pdf not in text_cache:
            try:
                text_cache[pdf] = page_texts(pdf)
            except Exception:  # noqa: BLE001
                text_cache[pdf] = []
        pages = text_cache[pdf]
        page = next((ref["page"] for ref in rec["datasheet_refs"] if ref["url"] == url and ref["page"]), None)
        if page is None and len(pages) <= 2:
            page = 1
        if not page or page > len(pages) or not pages[page - 1].strip():
            skipped["no_page_or_text"] += 1
            continue
        try:
            _fam, quad = family_for(rec["device_type"])
        except PackageError:
            skipped["type"] += 1
            continue
        pins = signal_pins(rec)
        body = (nominal(rec, "body_size_x"), nominal(rec, "body_size_y"))
        pitch = nominal(rec, "pitch")
        text = pages[page - 1] + ("\n" + pages[page] if page < len(pages) else "")
        if "auto" in use:
            dbody, dpitch, _ev = detect_body_and_pitch(text, pins)
            if rec["family"] == "gullwing" and dbody and not quad:
                pass
            stats["~detect"]["n"] += 1
            if dbody and body[0] and abs(dbody[0] - body[0]) < 0.05 and abs(dbody[1] - body[1]) < 0.05:
                stats["~detect"]["body_ok"] += 1
            if dbody:
                stats["~detect"]["body_found"] += 1
            if dpitch and abs(dpitch - pitch) < 1e-3:
                stats["~detect"]["pitch_ok"] += 1
            if dpitch:
                stats["~detect"]["pitch_found"] += 1
            body = dbody or (None, None)
            pitch = dpitch
            use_b, use_p = dbody is not None and "match" not in use, dpitch is not None
        else:
            use_b, use_p = "body" in use, "pitch" in use
        same_sheet = {r["id"] for r in data if url in r["datasheet_urls"]}
        tpl = choose_template(rec["device_type"], pins,
                              body=body if use_b else None,
                              pitch=pitch if use_p else None,
                              has_ep="EP_size_x" in rec["params"] if rec["family"] == "no_lead" else None,
                              exclude=same_sheet | {rec["id"]})
        hints = {}
        if use_b:
            hints.update(body_size_x=body[0], body_size_y=body[1])
        if use_p:
            hints["pitch"] = pitch
        refs = tpl.refs()
        if "match" in use:
            tpl, ex = match_template(text, rec["device_type"], pins, hints,
                                     has_ep="EP_size_x" in rec["params"] if rec["family"] == "no_lead" else None,
                                     exclude=same_sheet | {rec["id"]})
            refs = tpl.refs()
        else:
            ex = extract_dimensions(text, refs, rec["family"], quad, hints, n_pins=pins)
        adj = adjust_refs(refs, rec["family"], hints)
        cases += 1
        wrong = []
        for key in DIM_KEYS[rec["family"]]:
            truth = nominal(rec, key)
            if truth is None:
                continue
            s = stats[key]
            s["n"] += 1
            if key in adj and close(adj[key], truth):
                s["template_ok"] += 1
            got = ex.dims.get(key)
            if (got is not None and matches(got.value, rec, key)) or (got is None and key in adj and close(adj[key], truth)):
                s["final_ok"] += 1
            if got is None or got.source == "hint":
                if got is not None:
                    s["hint"] += 1
                continue
            s["extracted"] += 1
            if matches(got.value, rec, key):
                s["correct"] += 1
                s["correct_" + got.source] += 1
            else:
                wrong.append(f"{key}: got {got.value.center:.3f} ({got.source}: {got.text!r}) want {truth:.3f}")
            s["from_" + got.source] += 1
        if wrong:
            worst.append((len(wrong), rec["id"], f"page {page} tpl {tpl.name}", wrong))
        if args.limit and cases >= args.limit:
            break

    if len(text_cache) != n_cached:
        cache_file.parent.mkdir(exist_ok=True)
        cache_file.write_bytes(pickle.dumps(text_cache))
    print(f"cases: {cases}   skipped: {dict(skipped)}   hints: {args.hints}")
    print(f"{'parameter':16} {'n':>4} {'template':>9} {'found':>7} {'correct':>8} {'precision':>9} {'FINAL':>6}  table/drawing")
    tot = Counter()
    if "~detect" in stats:
        d = stats.pop("~detect")
        print(f"auto-detect: body found {d['body_found']}/{d['n']}, right {d['body_ok']}; "
              f"pitch found {d['pitch_found']}/{d['n']}, right {d['pitch_ok']}")
    for key in sorted(stats, key=lambda k: -stats[k]["n"]):
        s = stats[key]
        if key in ("pitch", "body_size_x", "body_size_y") and s["hint"] == s["n"]:
            print(f"{key:16} {s['n']:4d}  (given as hint)")
            continue
        found, corr = s["extracted"], s["correct"]
        prec = corr / found if found else 0
        print(f"{key:16} {s['n']:4d} {s['template_ok'] / s['n']:9.0%} {found / s['n']:7.0%} {corr / s['n']:8.0%} {prec:9.0%}"
              f" {s['final_ok'] / s['n']:6.0%}  {s['from_table']}/{s['from_drawing']}")
        if key in CRITICAL:
            tot.update({k: s[k] for k in ("n", "template_ok", "extracted", "correct", "final_ok")})
    if tot["n"]:
        print(f"{'CRITICAL (rest)':16} {tot['n']:4d} {tot['template_ok'] / tot['n']:9.0%} {tot['extracted'] / tot['n']:7.0%}"
              f" {tot['correct'] / tot['n']:8.0%} {tot['correct'] / max(tot['extracted'], 1):9.0%}"
              f" {tot['final_ok'] / tot['n']:6.0%}")
    for n, rid, info, wrong in sorted(worst, reverse=True)[: args.show]:
        print(f"\n{rid} ({info})")
        for w in wrong[:6]:
            print("   ", w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
