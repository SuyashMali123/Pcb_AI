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
