# training (phase 1c): model A

Model A reads datasheet page text and answers with JSON:

- **dims**: the package drawing page -> `{"units": "mm", "pitch": [min, nom, max], "body_size_x": [...], ...}`
- **pins**: the pin table page(s) -> `{"pins": [["1", "VDD"], ["2", "GND"], ...]}`

It is a small instruction model (default `Qwen/Qwen2.5-1.5B-Instruct`, Apache-2.0) fine-tuned with
QLoRA on a free Kaggle T4, then run on the PC on the CPU (llama.cpp / Ollama). It does not replace
the rule-based readers in `pcbai/`: `python -m pcbai part ... --model <gguf>` runs both and merges
them (agreement raises confidence, the model fills values the rules could not find, a confident rule
value that disagrees is kept and the disagreement shown for review).

## 1. Build the training set (on the PC)

```bash
python -m data_pipeline.select_pin_train --size 1200                                  # pin-table datasheets
python -m data_pipeline.download_datasheets --params data/processed/pin_train_sample.jsonl
python -m data_pipeline.build_training_set                                            # -> data/training/
```

| | real pages (KiCad labels) | synthetic (rendered from KiCad data) |
|---|---|---|
| dims | drawing pages of the downloaded package datasheets; used only when at least 3 labelled values, one a body size, are printed on the page, and only printed values are in the answer | JEDEC letter tables (mm, inch, both columns, min/max only, broken rows, distractor rows) and drawing callouts (`±`, `BSC`, `MAX`, stacked pairs) |
| pins | pin-table pages of KiCad stock symbols' datasheets; used when at least 80% of the names are printed | TI-style (name first), number-first, grouped (`4-6 GND`), two-column tables |

With the datasheets downloaded so far (2026-12-23) it gives:

| split | dims real | dims synthetic | pins real | pins synthetic | total |
|---|---|---|---|---|---|
| train | 342 | 2,145 | 340 | 4,000 | 6,827 |
| val | 35 | – | 47 | – | 82 |
| test | 44 | – | 91 | – | 135 |

Building takes about 12 minutes on an i5 (text extraction of ~1,700 PDFs, cached in `build/`).
The untrained base model (0.5B, smoke test) scores 19% of dimensions and 28% of pin names right on
test pages: the number to beat.

Validation and test hold real pages only, split by datasheet; the 100-symbol pin evaluation sample
is always test; nothing synthetic is made from a package or symbol whose datasheet is in
validation or test. `data/training/stats.json` has the counts.

**The training set is private.** It contains datasheet text (the manufacturers' copyright) and
labels derived from GPL-3.0 / CC-BY-SA-4.0 KiCad data. Upload it to Kaggle as a *private* dataset;
never publish it or the folder.

## 2. Train on Kaggle

1. Kaggle -> Datasets -> New Dataset: upload `data/training/train.jsonl`, `val.jsonl`, `test.jsonl`,
   visibility **Private**.
2. Kaggle -> Code -> New Notebook -> File -> Import Notebook: `training/model_a_qlora.ipynb`.
3. Settings: Accelerator **GPU T4 x2**, Internet **On**. Add Input: your dataset.
4. Run All (about 1.5-3 hours). Download from the Output tab: `model-a/model-a.q8_0.gguf`,
   `model-a/Modelfile`, `model-a/eval.json` (and `model-a/adapter/` if you want to train further).

The notebook clones this repository for `pcbai/llm.py`, so prompts and scoring are the same as on
the PC. Change `CFG` in its second cell for a bigger base model (`Qwen/Qwen2.5-3B-Instruct`; needs
16 GB RAM on the PC) or more epochs. On Colab: same notebook, upload the three files next to it in
`data/training/`.

`training/model_a_qlora.py` is the notebook's source (Jupyter percent format); after editing it run
`python training/make_notebook.py`. `PCBAI_SMOKE=1 python training/model_a_qlora.py` runs the whole
notebook on the CPU with a 0.5B model and 8 samples (about a minute): a check that the code works,
not a training run.

## 3. Use it on the PC

See `inference/README.md`.
