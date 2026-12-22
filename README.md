# pcb-ai

An open, locally runnable AI assistant for KiCad 8/9 PCB design.

The goal: give it component datasheets plus a request such as *"4-layer, 50 x 40 mm,
STM32 + USB-C + 3.3 V buck"*, and get back KiCad symbols, footprints, 3D STEP models,
a schematic and a routed board that pass ERC/DRC — for an engineer to review.

**Design principle:** the model *decides*, deterministic tools *draw*. The model never
writes pad coordinates freehand; it produces parameters that KiCad's own footprint
generator, CadQuery and `kicad-cli` turn into geometry and check.

## Status

| Phase | What | State |
|---|---|---|
| 1a | Dataset: datasheet URL -> package dimensions (from kicad-footprint-generator) | **working** |
| 1b | Datasheet PDF download + page selection | download working; page selection next |
| 1c | Fine-tune model A: datasheet pages -> package parameter JSON | planned |
| 1d | Generators: parameters -> `.kicad_sym` / `.kicad_mod` / `.step` | planned |
| 2 | Model B: text spec -> netlist (SKiDL), checked with `kicad-cli sch erc` | planned |
| 3 | Placement + routing (Freerouting + rules), checked with `kicad-cli pcb drc` | planned |

## Minimum configuration

Training runs in the cloud (Kaggle / Colab free GPUs). Everything else runs on a laptop.

| | Minimum | Recommended |
|---|---|---|
| CPU | Intel i5 12th gen (or equivalent) | same |
| RAM | 8 GB (1.5–3B model) | 16 GB (7B model, 4-bit) |
| GPU | none (CPU inference; Intel Iris Xe optional via OpenVINO) | same |
| Disk | 20 GB free | 50 GB |
| Software | Python 3.10+, git, KiCad 8 or 9, Java 17 (Freerouting) | |

## Repository layout

```
data_pipeline/   scripts that fetch sources and build datasets
generators/      parameters -> symbol / footprint / STEP (phase 1d)
training/        Kaggle/Colab fine-tuning notebooks (phase 1c)
inference/       local model serving + ERC/DRC check loop
tests/           unit tests (python -m unittest -v)
data/            created by the scripts, never committed (see below)
```

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

./data_pipeline/fetch_sources.sh                       # shallow-clone upstream sources
python -m data_pipeline.collect_footprint_params       # -> data/processed/footprint_params.jsonl
python -m data_pipeline.download_datasheets --limit 20 # try a few, then run without --limit
python -m unittest -v
```

`collect_footprint_params` produces one JSON record per package (about 1,100 today):
the package name and family, pin counts, datasheet URL(s), every dimension normalised to
`{min, nom, max}` in mm with the same rules as the generator's `TolerancedSize` parser,
the full raw parameters, and provenance (source repo, commit, file, licence). Records with
inconsistent upstream data (e.g. min > max) keep an entry in `dimension_errors` so training
can filter them.

`download_datasheets` is resumable and polite (one request at a time, 2 s between requests
to the same host). Every attempt is logged in `data/raw/datasheets/manifest.jsonl`; only
real PDFs are kept.

## Data and licences

Nothing under `data/` is committed. The scripts rebuild it.

- **kicad-footprint-generator** data is GPL-3.0-or-later. The derived
  `footprint_params.jsonl` must be treated as GPL-3.0-or-later too.
- **Datasheets** are the manufacturers' copyright. They are downloaded for local
  processing only and are never redistributed.
- Trained model weights will be published separately (Git LFS or Hugging Face Hub)
  once the licensing of the training data has been reviewed.

The licence for this repository's own code has not been chosen yet.
