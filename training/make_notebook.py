"""training/model_a_qlora.py (percent format) -> training/model_a_qlora.ipynb

    python training/make_notebook.py
"""

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def convert(src: Path, dst: Path) -> None:
    cells = []
    for chunk in re.split(r"^# %%", src.read_text(encoding="utf-8"), flags=re.M)[1:]:
        head, _, body = chunk.partition("\n")
        if head.strip() == "[markdown]":
            text = "\n".join(ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in body.strip("\n").splitlines())
            cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})
        else:
            code = body.strip("\n")
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                          "source": code.splitlines(keepends=True)})
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"},
                       "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}}}
    dst.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    convert(HERE / "model_a_qlora.py", HERE / "model_a_qlora.ipynb")
    print("wrote", HERE / "model_a_qlora.ipynb")
