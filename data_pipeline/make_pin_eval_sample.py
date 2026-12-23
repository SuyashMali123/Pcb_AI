"""Pick a reproducible sample of KiCad stock symbols for the pin-table evaluation.

Single-unit symbols with 5-64 pins and a direct PDF datasheet link, at most 12 per
manufacturer site and 8 per library, seed 7. Then download their datasheets:

    python -m data_pipeline.make_pin_eval_sample
    python -m data_pipeline.download_datasheets --params data/processed/pin_eval_sample.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

LIBS = ("Regulator_Linear", "Regulator_Switching", "Interface_UART", "Interface_USB", "Interface_CAN_LIN",
        "Sensor_Temperature", "Sensor_Humidity", "Sensor_Motion", "Power_Management", "Driver_Motor",
        "Driver_FET", "Battery_Management", "Interface_Expansion", "Memory_EEPROM", "Sensor_Current",
        "Amplifier_Instrumentation", "Analog_ADC", "Analog_DAC", "Timer_RTC", "Interface_I2C",
        "Converter_DCDC", "Reference_Voltage", "Power_Protection")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--symbols", type=Path, default=Path("data/processed/symbol_pins.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/pin_eval_sample.jsonl"))
    ap.add_argument("--size", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    recs = [json.loads(line) for line in args.symbols.open(encoding="utf-8")]
    cand = [r for r in recs if r["library"] in LIBS and r["datasheet_urls"]
            and r["datasheet_urls"][0].lower().split("?")[0].endswith(".pdf")
            and 5 <= len(r["pins"]) <= 64 and len({p["unit"] for p in r["pins"]}) == 1]
    random.seed(args.seed)
    random.shuffle(cand)
    host: Counter[str] = Counter()
    lib: Counter[str] = Counter()
    seen: set[str] = set()
    out = []
    for r in cand:
        url = r["datasheet_urls"][0]
        h = urlparse(url).netloc
        if url in seen or host[h] >= 12 or lib[r["library"]] >= 8:
            continue
        seen.add(url)
        host[h] += 1
        lib[r["library"]] += 1
        out.append(r)
        if len(out) >= args.size:
            break
    with args.out.open("w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {len(out)} symbols to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
