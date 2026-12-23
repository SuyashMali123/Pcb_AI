"""Run kicad-cli, whether KiCad is installed natively or as a Flatpak."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

FLATPAK_APP = "org.kicad.KiCad"


def kicad_cli_command(extra_paths: list[Path] | None = None) -> list[str] | None:
    """Return the command prefix that runs kicad-cli, or None if KiCad is missing."""
    native = shutil.which("kicad-cli")
    if native:
        return [native]
    if shutil.which("flatpak"):
        probe = subprocess.run(["flatpak", "info", FLATPAK_APP], capture_output=True, text=True)
        if probe.returncode == 0:
            cmd = ["flatpak", "run"]
            for path in extra_paths or []:
                cmd.append(f"--filesystem={path.resolve()}")
            return cmd + ["--command=kicad-cli", FLATPAK_APP]
    return None


def kicad_version() -> str | None:
    cmd = kicad_cli_command()
    if cmd is None:
        return None
    out = subprocess.run(cmd + ["version"], capture_output=True, text=True, timeout=120)
    return out.stdout.strip().splitlines()[-1] if out.returncode == 0 and out.stdout.strip() else None


def check_footprint_library(pretty_dir: Path, timeout_s: int = 300) -> tuple[bool, str]:
    """Load every footprint in a .pretty folder with kicad-cli (by plotting it to SVG).

    Returns (ok, log). ok is False if KiCad is missing or any footprint fails to load.
    """
    with tempfile.TemporaryDirectory(prefix="pcbai_svg_", dir=pretty_dir.parent) as tmp:
        cmd = kicad_cli_command([pretty_dir.parent])
        if cmd is None:
            return False, "kicad-cli not found (install KiCad 9+)"
        proc = subprocess.run(
            cmd + ["fp", "export", "svg", "--output", tmp, str(pretty_dir.resolve())],
            capture_output=True, text=True, timeout=timeout_s,
        )
        log = proc.stdout + proc.stderr
        expected = len(list(pretty_dir.glob("*.kicad_mod")))
        plotted = len(list(Path(tmp).glob("*.svg")))
        ok = proc.returncode == 0 and plotted == expected and "rror" not in log
        return ok, f"{plotted}/{expected} footprints loaded\n{log}"


def check_symbol_library(sym_file: Path, timeout_s: int = 300) -> tuple[bool, str, list[Path]]:
    """Load a .kicad_sym with kicad-cli by plotting every symbol to SVG.

    Returns (ok, log, svg_files). The SVGs are kept next to the library in
    <name>_svg/ so they can be looked at. ok is False if KiCad is missing, the file
    does not parse, or a symbol fails to plot.
    """
    from pcbai.sexpr import loads

    out_dir = sym_file.parent / f"{sym_file.stem}_svg"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.svg"):
        old.unlink()
    cmd = kicad_cli_command([sym_file.parent])
    if cmd is None:
        return False, "kicad-cli not found (install KiCad 9+)", []
    proc = subprocess.run(
        cmd + ["sym", "export", "svg", "--output", str(out_dir.resolve()), str(sym_file.resolve())],
        capture_output=True, text=True, timeout=timeout_s,
    )
    log = proc.stdout + proc.stderr
    lib = loads(sym_file.read_text(encoding="utf-8"))
    expected = sum(1 for c in lib if isinstance(c, list) and c and c[0] == "symbol")
    svgs = sorted(out_dir.glob("*.svg"))
    ok = proc.returncode == 0 and len(svgs) >= expected and "rror" not in log
    return ok, f"{len(svgs)} SVGs for {expected} symbols\n{log}", svgs
