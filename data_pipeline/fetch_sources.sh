#!/usr/bin/env bash
# Shallow-clone the upstream sources the dataset is built from into data/raw/.
# Re-running updates nothing that already exists; delete a folder to re-fetch it.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
mkdir -p "$RAW"

clone() {
    local name="$1" url="$2"
    if [ -d "$RAW/$name/.git" ]; then
        echo "[skip] $name already present ($(git -C "$RAW/$name" rev-parse --short HEAD))"
    else
        echo "[clone] $name"
        git clone --quiet --depth 1 "$url" "$RAW/$name"
    fi
}

# Footprint generator: package dimensions + datasheet URLs (GPL-3.0-or-later)
clone kicad-footprint-generator https://gitlab.com/kicad/libraries/kicad-footprint-generator.git
