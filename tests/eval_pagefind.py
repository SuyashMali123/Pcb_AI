"""Measure the page finder against the page numbers KiCad librarians recorded.

395 packages in footprint_params.jsonl carry a datasheet page reference
({url, page}); for those whose PDF was downloaded, check where the recorded
page lands in our ranking. Run:

    python -m tests.eval_pagefind
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pcbai.pagefind import PackageHint, _fmt, page_texts, rank_pages


def hint_for(record: dict) -> PackageHint:
    dims = record["dimensions_mm"]
    nx, ny = record.get("num_pins_x") or 0, record.get("num_pins_y") or 0
    pins = None
    if isinstance(nx, int) and isinstance(ny, int) and (nx or ny):
        pins = 2 * (nx + ny)
    return PackageHint(
        device_type=record.get("device_type"),
        pin_count=pins,
        body_x=dims.get("body_size_x", {}).get("nom"),
        body_y=dims.get("body_size_y", {}).get("nom"),
        pitch=dims.get("pitch", {}).get("nom"),
    )


def evaluate(case: tuple[str, int, dict]) -> dict:
    pdf, page, record = case
    try:
        texts = page_texts(Path(pdf))
    except Exception as exc:
        return {"id": record["id"], "status": "unreadable", "error": str(exc)[:100]}
    if page > len(texts):
        return {"id": record["id"], "status": "page_out_of_range"}
    if not texts[page - 1].strip():
        return {"id": record["id"], "status": "target_page_has_no_text"}
    # Recorded pages often refer to an older datasheet revision. Trust a label only
    # if that page really contains at least two of the expected dimensions.
    hint = hint_for(record)
    target = texts[page - 1]
    dims = [v for v in (hint.body_x, hint.body_y, hint.pitch) if v]
    found = sum(any(f in target for f in _fmt(v)) for v in dims)
    if found < min(2, len(dims)) or not dims:
        return {"id": record["id"], "status": "label_not_confirmed_by_page_text"}
    ranked = [s.page for s in rank_pages(Path(pdf), hint, texts)]
    rank = ranked.index(page) + 1
    near = min(ranked.index(p) + 1 for p in (page - 1, page, page + 1) if p in ranked)
    return {"id": record["id"], "status": "ok", "rank": rank, "rank_pm1": near,
            "pages": len(texts)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", type=Path, default=Path("data/processed/footprint_params.jsonl"))
    parser.add_argument("--datasheets", type=Path, default=Path("data/raw/datasheets"))
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()

    files: dict[str, str] = {}
    for line in (args.datasheets / "manifest.jsonl").open(encoding="utf-8"):
        entry = json.loads(line)
        if entry["status"] == "ok":
            files[entry["url"].split("#", 1)[0].rstrip("/")] = str(args.datasheets / entry["file"])

    cases, seen = [], set()
    for line in args.params.open(encoding="utf-8"):
        record = json.loads(line)
        for ref in record["datasheet_refs"]:
            if ref["page"] and ref["url"] in files and (ref["url"], ref["page"]) not in seen:
                seen.add((ref["url"], ref["page"]))
                cases.append((files[ref["url"]], ref["page"], record))
                break

    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(evaluate, cases))

    ok = [r for r in results if r["status"] == "ok"]
    multi = [r for r in ok if r["pages"] > 3]
    print(f"cases with a recorded page and a downloaded PDF: {len(results)}")
    for status in sorted({r["status"] for r in results} - {"ok"}):
        print(f"  skipped ({status}): {sum(r['status'] == status for r in results)}")

    def report(label: str, rows: list[dict]) -> None:
        if not rows:
            return
        n = len(rows)
        top1 = sum(r["rank"] == 1 for r in rows) / n
        top3 = sum(r["rank"] <= 3 for r in rows) / n
        near1 = sum(r["rank_pm1"] == 1 for r in rows) / n
        print(f"{label:<34} n={n:<4} top-1 {top1:5.1%}  top-3 {top3:5.1%}  top-1 within ±1 page {near1:5.1%}")

    report("all evaluated", ok)
    report("datasheets with more than 3 pages", multi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
