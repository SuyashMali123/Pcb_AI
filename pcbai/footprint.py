"""Package parameters -> KiCad footprint (.kicad_mod), via KiCad's own generator.

The model (or a human) decides the numbers; KiCad's footprint generator applies
IPC-7351 rules and KiCad Library Conventions to draw pads, courtyard, silkscreen
and fab layers. We never write pad coordinates ourselves.

The generator is pinned to the last commit that writes the KiCad 9 file format
(version 20241229), so the output opens in KiCad 9 and later. See
data_pipeline/fetch_sources.sh.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from pcbai.sources import parse_sources

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GENERATOR_DIR = REPO_ROOT / "data" / "raw" / "kfg-kicad9"

# Package families whose generator is driven by YAML specs (the ones we support).
SUPPORTED_FAMILIES = {
    "gullwing": "package/gullwing",    # SOIC, SSOP, TSSOP, MSOP, QFP, SOT
    "no_lead": "package/no_lead",      # QFN, DFN, SON, LGA
    "grid_array": "package/grid_array",  # BGA, LGA grid
    "PLCC": "package/PLCC",
}

TEMP_PREFIX = "zz_pcbai_tmp_"


class FootprintError(RuntimeError):
    """The generator rejected the parameters or produced no footprint."""


@dataclass
class FootprintResult:
    files: list[Path]
    log: str = ""
    warnings: list[str] = field(default_factory=list)


def dims_to_generator(dimensions_mm: dict[str, dict[str, float]]) -> dict[str, Any]:
    """Convert our {"min","nom","max"} dimensions into the generator's YAML form."""
    out: dict[str, Any] = {}
    for key, rng in dimensions_mm.items():
        lo, nom, hi = rng.get("min"), rng.get("nom"), rng.get("max")
        if lo is not None and hi is not None and lo == hi == nom:
            out[key] = nom
        else:
            entry = {}
            if lo is not None:
                entry["minimum"] = lo
            if nom is not None:
                entry["nominal"] = nom
            if hi is not None:
                entry["maximum"] = hi
            out[key] = entry
    return out


def restore_int_keys(value: Any) -> Any:
    """JSON turns YAML integer keys (e.g. pad_overrides: {1: ...}) into strings;
    the generator matches pads by int, so convert digit-only keys back."""
    if isinstance(value, dict):
        return {(int(k) if isinstance(k, str) and k.isdigit() else k): restore_int_keys(v)
                for k, v in value.items()}
    if isinstance(value, list):
        return [restore_int_keys(v) for v in value]
    return value


def glob_escape(text: str) -> str:
    """Escape fnmatch wildcards so a part name is matched literally."""
    return "".join(f"[{c}]" if c in "*?[]" else c for c in text)


def build_spec(params: dict[str, Any], datasheet: str | None = None) -> dict[str, Any]:
    """Validate and complete a generator spec from a parameter dict."""
    spec = restore_int_keys(dict(params))
    spec.pop("inherit", None)
    if datasheet:
        spec["size_source"] = datasheet
    # the pinned generator expects plain text; newer data uses {url, page} dicts
    spec["size_source"] = parse_sources(spec.get("size_source"))[1]
    if not spec["size_source"]:
        raise FootprintError("a datasheet URL or reference (size_source) is required")
    for key in ("body_size_x", "body_size_y"):
        if key not in spec:
            raise FootprintError(f"missing required parameter: {key}")
    if "pitch" not in spec and not ("pitch_x" in spec and "pitch_y" in spec):
        raise FootprintError("missing required parameter: pitch (or pitch_x and pitch_y)")
    return spec


def generate_footprint(
    family: str,
    params: dict[str, Any],
    out_dir: Path,
    datasheet: str | None = None,
    name: str | None = None,
    generator_dir: Path = DEFAULT_GENERATOR_DIR,
    timeout_s: int = 120,
) -> FootprintResult:
    """Run KiCad's footprint generator for one package and copy the result to out_dir.

    Args:
        family: one of SUPPORTED_FAMILIES (e.g. "no_lead" for QFN/DFN).
        params: generator-format parameters (as in footprint_params.jsonl "params"),
            or built with dims_to_generator() plus pin counts.
        out_dir: where the <Library>.pretty/<name>.kicad_mod files are written.
        datasheet: URL or reference stored in the footprint description.
        name: part key; becomes the footprint name when the spec sets
            name_equal_to_key, otherwise the generator derives the name from the
            dimensions.
    """
    if family not in SUPPORTED_FAMILIES:
        raise FootprintError(f"unsupported family {family!r}; use one of {sorted(SUPPORTED_FAMILIES)}")
    generator_name = SUPPORTED_FAMILIES[family]
    spec = build_spec(params, datasheet)

    data_dir = generator_dir / "data" / generator_name
    script_dir = generator_dir / "src" / "generators"
    if not (script_dir / "generate.py").is_file() or not data_dir.is_dir():
        raise FootprintError(f"generator not found at {generator_dir}; run data_pipeline/fetch_sources.sh")

    token = uuid.uuid4().hex[:12]
    part_key = name or f"PCBAI_{token}"
    if any(c in part_key for c in "/\\\n"):
        raise FootprintError(f"invalid part name {part_key!r}")
    spec_file = data_dir / f"{TEMP_PREFIX}{token}.yaml"
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="pcbai_fp_") as tmp:
        try:
            spec_file.write_text(yaml.safe_dump({part_key: spec}, sort_keys=False), encoding="utf-8")
            cmd = [
                sys.executable, "generate.py",
                "-g", generator_name,
                "-c", f"*{spec_file.name}",
                "-p", glob_escape(part_key),
                "-f", tmp,
                "-j", "1",
            ]
            proc = subprocess.run(cmd, cwd=script_dir, capture_output=True, text=True,
                                  timeout=timeout_s, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        finally:
            spec_file.unlink(missing_ok=True)

        log = proc.stdout + proc.stderr
        produced = sorted(Path(tmp).rglob("*.kicad_mod"))
        if proc.returncode != 0 or not produced:
            tail = "\n".join(log.strip().splitlines()[-15:])
            raise FootprintError(f"generator failed (exit {proc.returncode}):\n{tail}")

        files: list[Path] = []
        for src in produced:
            dest = out_dir / src.relative_to(tmp)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            files.append(dest)

    warnings = [line for line in log.splitlines() if "WARNING" in line.upper()]
    return FootprintResult(files=files, log=log, warnings=warnings)
