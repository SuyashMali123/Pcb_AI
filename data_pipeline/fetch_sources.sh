#!/usr/bin/env bash
# Fetch the upstream sources into data/raw/ (git-ignored).
#  - kicad-footprint-generator (latest): package dimensions + datasheet links for the dataset
#  - kfg-kicad9: the same repo pinned to the last commit that writes the KiCad 9 file
#    format (20241229), used by pcbai.footprint so output opens in KiCad 9 and later.
# Re-running skips what already exists; delete a folder to re-fetch it.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
URL=https://gitlab.com/kicad/libraries/kicad-footprint-generator.git
PIN=fdec6c0f5104455ba4b5207e033c51c5fed750a5   # 2026-02-07, last KiCad 9 format commit
mkdir -p "$RAW"

if [ -d "$RAW/kicad-footprint-generator/.git" ]; then
    echo "[skip] kicad-footprint-generator ($(git -C "$RAW/kicad-footprint-generator" rev-parse --short HEAD))"
else
    echo "[clone] kicad-footprint-generator"
    git clone --quiet --depth 1 "$URL" "$RAW/kicad-footprint-generator"
fi

if [ -d "$RAW/kfg-kicad9" ]; then
    echo "[skip] kfg-kicad9 ($(git -C "$RAW/kfg-kicad9" rev-parse --short HEAD))"
else
    echo "[clone] kfg-kicad9 @ ${PIN:0:8}"
    git init --quiet "$RAW/kfg-kicad9"
    git -C "$RAW/kfg-kicad9" fetch --quiet --depth 1 "$URL" "$PIN"
    git -C "$RAW/kfg-kicad9" checkout --quiet --detach FETCH_HEAD
fi

echo
echo "Install the pinned generator into your environment with:"
echo "    pip install -e data/raw/kfg-kicad9"
