"""Build the "datasheet -> footprint parameters" dataset from kicad-footprint-generator.

Every package definition in the generator's YAML files carries the dimensions a
librarian read out of a datasheet, and usually the datasheet URL itself
(``size_source``). This script flattens those definitions into one JSON record
per package: inheritance resolved, dimensions normalised to min/nominal/max in
mm using the same rules as the generator's own ``TolerancedSize`` parser.

Usage:
    python -m data_pipeline.collect_footprint_params \
        --source data/raw/kicad-footprint-generator \
        --out data/processed/footprint_params.jsonl

The output is derived from GPL-3.0-or-later files: keep it out of git and
redistribute it only under that licence.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from pcbai.sources import parse_sources

SOURCE_REPO = "https://gitlab.com/kicad/libraries/kicad-footprint-generator"
SOURCE_LICENSE = "GPL-3.0-or-later"

# Files that hold no current footprint definitions.
SKIP_FILES = {"cq_parameters_obsolete.yaml"}

# Top-level keys that are file-wide settings, not packages.
DEFAULTS_KEY = "default_parameters"

# Physical dimensions (mm) worth normalising. Everything else is kept raw in "params".
DIMENSION_KEYS = (
    "pitch",
    "pitch_x",
    "pitch_y",
    "body_size_x",
    "body_size_y",
    "body_height",
    "overall_size_x",
    "overall_size_y",
    "overall_height",
    "body_pcb_gap",
    "lead_width",
    "lead_len",
    "lead_height",
    "lead_center_to_center_x",
    "lead_center_to_center_y",
    "EP_size_x",
    "EP_size_y",
    "EP_mask_x",
    "EP_mask_y",
    "pad_width",
    "pad_length",
    "pad_center_to_center_x",
    "pad_center_to_center_y",
    "ball_diameter",
    "pad_diameter",
)

class DimensionError(ValueError):
    """A dimension value that the generator's grammar does not accept."""


def _range(nominal: float | None, minimum: float | None, maximum: float | None,
           tolerance: Any) -> dict[str, float]:
    """Mirror kilibs.util.toleranced_size.TolerancedSize.__init__."""
    if nominal is None:
        if minimum is None and maximum is None:
            raise DimensionError("need nominal, minimum or maximum")
        if minimum is None:
            nominal = maximum
        elif maximum is None:
            nominal = minimum
        else:
            nominal = (minimum + maximum) / 2

    if minimum is not None and maximum is not None:
        lo, hi = minimum, maximum
    elif tolerance is not None:
        if isinstance(tolerance, (int, float)):
            lo, hi = nominal - tolerance, nominal + tolerance
        elif isinstance(tolerance, (list, tuple)) and len(tolerance) == 2:
            t0, t1 = float(tolerance[0]), float(tolerance[1])
            if t0 < 0:
                lo, hi = nominal + t0, nominal + t1
            elif t1 < 0:
                lo, hi = nominal + t1, nominal + t0
            else:
                lo, hi = nominal - t0, nominal + t1
        else:
            raise DimensionError(f"bad tolerance {tolerance!r}")
    else:
        lo = hi = nominal

    if hi < lo:
        raise DimensionError(f"maximum {hi} < minimum {lo}")
    return {"min": round(lo, 6), "nom": round(float(nominal), 6), "max": round(hi, 6)}


def parse_dimension(value: Any) -> dict[str, float]:
    """Parse one YAML dimension into {"min", "nom", "max"} in mm.

    Accepts the generator's forms: a number, a dict with
    nominal/minimum/maximum/tolerance, or a string "nom", "nom +/- tol",
    "nom +tp -tn", "min..max" or "min..nom..max".
    """
    if isinstance(value, bool):
        raise DimensionError("boolean is not a dimension")
    if isinstance(value, (int, float)):
        return _range(float(value), None, None, None)
    if isinstance(value, dict):
        def num(key: str) -> float | None:
            v = value.get(key)
            return None if v is None else float(v)
        return _range(num("nominal"), num("minimum"), num("maximum"), value.get("tolerance"))
    if isinstance(value, str):
        s = re.sub(r"\s+", "", value)
        try:
            if "+/-" in s:
                nom, tol = s.split("+/-")
                return _range(float(nom), None, None, float(tol))
            if "+" in s and "-" in s.lstrip("-"):
                if s.count("+") > 1 or s.count("-") > 1:
                    raise DimensionError(f"too many tolerance signs in {value!r}")
                ip, im = s.find("+"), s.find("-")
                nom = float(s[: min(ip, im)])
                tol_minus = float(s[im: ip if im < ip else None])
                tol_plus = float(s[ip: im if im > ip else None])
                return _range(nom, None, None, [tol_minus, tol_plus])
            if ".." in s:
                parts = s.replace("...", "..").split("..")
                if len(parts) > 3:
                    raise DimensionError(f"too many '..' in {value!r}")
                nom = float(parts[1]) if len(parts) == 3 else None
                return _range(nom, float(parts[0]), float(parts[-1]), None)
            return _range(float(s), None, None, None)
        except ValueError as exc:
            if isinstance(exc, DimensionError):
                raise
            raise DimensionError(f"unrecognised dimension {value!r}") from exc
    raise DimensionError(f"unsupported type {type(value).__name__}")


def deep_fill(defaults: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    """Fill keys missing from target with deep copies from defaults, recursing into
    nested dicts; target wins on conflicts. Same semantics as the generator's
    dict_merge, so a child overriding only {nominal: x} keeps the parent's tolerance."""
    for key, value in defaults.items():
        if key not in target:
            target[key] = copy.deepcopy(value)
        elif isinstance(value, dict) and isinstance(target[key], dict):
            deep_fill(value, target[key])
    return target


def resolve(name: str, doc: dict[str, Any], defaults: dict[str, Any],
            _seen: tuple[str, ...] = ()) -> dict[str, Any]:
    """Resolve the inherit chain (deep merge, child wins), then fill file defaults."""
    def chain(key: str, seen: tuple[str, ...]) -> dict[str, Any]:
        if key in seen:
            raise ValueError(f"inherit cycle: {' -> '.join(seen + (key,))}")
        entry = doc[key]
        merged = copy.deepcopy({k: v for k, v in entry.items() if k != "inherit"})
        parent = entry.get("inherit")
        if parent is not None:
            if parent not in doc:
                raise ValueError(f"{key}: inherits unknown entry {parent!r}")
            deep_fill(chain(parent, seen + (key,)), merged)
        return merged

    return deep_fill(defaults, chain(name, _seen))


def extract_urls(size_source: Any) -> list[str]:
    """Unique datasheet URLs (without #page fragments) from a size_source value."""
    urls: list[str] = []
    for ref in parse_sources(size_source)[0]:
        if ref["url"] not in urls:
            urls.append(ref["url"])
    return urls


def to_jsonable(value: Any) -> Any:
    """YAML can yield dates and other non-JSON types; stringify them."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def git_commit(repo: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def collect(source: Path, include_unsourced: bool = False) -> tuple[list[dict], Counter]:
    """Return (records, stats) for every package definition under data/package."""
    package_dir = source / "data" / "package"
    if not package_dir.is_dir():
        raise SystemExit(f"not a kicad-footprint-generator checkout: {source}")

    commit = git_commit(source)
    stats: Counter = Counter()
    records: list[dict] = []
    seen_ids: set[str] = set()

    for path in sorted(package_dir.rglob("*.yaml")):
        if path.name in SKIP_FILES:
            continue
        rel = path.relative_to(source).as_posix()
        family = path.relative_to(package_dir).parts[0]
        with path.open(encoding="utf-8") as fh:
            documents = [d for d in yaml.safe_load_all(fh) if isinstance(d, dict)]

        for doc in documents:
            defaults = doc.get(DEFAULTS_KEY) or {}
            for name, entry in doc.items():
                if name == DEFAULTS_KEY or not isinstance(entry, dict):
                    continue
                stats["entries"] += 1
                try:
                    params = resolve(name, doc, defaults)
                except ValueError as exc:
                    stats["inherit_errors"] += 1
                    print(f"warn: {rel}: {exc}", file=sys.stderr)
                    continue

                refs, source_text = parse_sources(params.get("size_source"))
                urls = list(dict.fromkeys(ref["url"] for ref in refs))
                if not urls and not include_unsourced:
                    stats["skipped_no_url"] += 1
                    continue

                dims: dict[str, dict[str, float]] = {}
                dim_errors: dict[str, str] = {}
                for key in DIMENSION_KEYS:
                    if key in params and params[key] is not None:
                        try:
                            dims[key] = parse_dimension(params[key])
                        except DimensionError as exc:
                            dim_errors[key] = str(exc)
                if dim_errors:
                    stats["records_with_dim_errors"] += 1

                record_id = f"{family}/{name}"
                if record_id in seen_ids:
                    stats["duplicate_ids"] += 1
                    record_id = f"{family}/{path.stem}/{name}"
                seen_ids.add(record_id)

                records.append({
                    "id": record_id,
                    "name": name,
                    "family": family,
                    "device_type": params.get("device_type"),
                    "manufacturer": params.get("manufacturer"),
                    "library": params.get("library"),
                    "num_pins_x": params.get("num_pins_x"),
                    "num_pins_y": params.get("num_pins_y"),
                    "datasheet_urls": urls,
                    "datasheet_refs": refs,
                    "size_source": source_text,
                    "dimensions_mm": dims,
                    "dimension_errors": dim_errors,
                    "params": to_jsonable(params),
                    "provenance": {
                        "repo": SOURCE_REPO,
                        "commit": commit,
                        "file": rel,
                        "license": SOURCE_LICENSE,
                    },
                })
                stats["records"] += 1
                stats[f"family:{family}"] += 1
    return records, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=Path("data/raw/kicad-footprint-generator"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/footprint_params.jsonl"))
    parser.add_argument("--include-unsourced", action="store_true",
                        help="also keep packages with no datasheet URL")
    args = parser.parse_args(argv)

    records, stats = collect(args.source, args.include_unsourced)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    unique_urls = {u for r in records for u in r["datasheet_urls"]}
    print(f"wrote {len(records)} records to {args.out}")
    print(f"unique datasheet URLs: {len(unique_urls)}")
    for key, count in sorted(stats.items()):
        print(f"  {key}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
