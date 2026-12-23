"""Model A: datasheet page text -> package dimensions / pin table, as JSON.

The prompts here are used both to build the training set (data_pipeline/build_training_set.py)
and at inference, so what the model sees when it runs is exactly what it was trained on.

The model runs locally, one of:

- a GGUF file through llama-cpp-python (in-process, CPU):   PCBAI_MODEL=/path/model-a.Q4_K_M.gguf
- a llama.cpp server (``llama-server -m model.gguf``):        PCBAI_MODEL=http://127.0.0.1:8080
- Ollama (``ollama create pcbai-a -f Modelfile``):            PCBAI_MODEL=ollama:pcbai-a

Nothing is sent anywhere else.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DIMS_SYSTEM = ("You read IC package drawings. From the datasheet page text, report the package "
               "dimensions that the page states. Answer with one JSON object and nothing else.")
PINS_SYSTEM = ("You read IC datasheets. From the page text, report the pin table: every pin number "
               "with its pin name. Answer with one JSON object and nothing else.")

DIM_KEYS_ALL = ("pitch", "body_size_x", "body_size_y", "overall_size_x", "overall_size_y", "overall_height",
                "body_height", "body_pcb_gap", "lead_width", "lead_len", "lead_height", "EP_size_x", "EP_size_y")
MAX_CHARS = 6000

_DIM_LINE = re.compile(r"\d*\.\d+")
_PIN_LINE = re.compile(r"^\s*(?:[A-Z]?\d{1,3}(?:\s*[,\-–]\s*\d{1,3})*)\s+[A-Z~/_][A-Z0-9_/+\-#~]{0,20}\b")


def prepare_text(text: str, task: str, max_chars: int = MAX_CHARS) -> str:
    """Tidy pypdf text and, if too long, keep the window that looks most like the
    dimension table / pin table."""
    lines = [re.sub(r"[ \t\u00a0]+", " ", ln).strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    joined = "\n".join(lines)
    if len(joined) <= max_chars:
        return joined
    if task == "dims":
        score = [len(_DIM_LINE.findall(ln)) + 3 * bool(re.match(r"^(A1|A2|A3|A|b|c|D1|D2|D|E1|E2|E|e|L)\b", ln))
                 for ln in lines]
    else:
        score = [3 * bool(_PIN_LINE.match(ln)) + ("pin" in ln.lower()) for ln in lines]
    best, best_s = (0, 0), -1
    i = 0
    total = 0
    s = 0
    for j, ln in enumerate(lines):     # sliding window over lines, at most max_chars long
        total += len(ln) + 1
        s += score[j]
        while total > max_chars and i <= j:
            total -= len(lines[i]) + 1
            s -= score[i]
            i += 1
        if s > best_s:
            best_s, best = s, (i, j + 1)
    return "\n".join(lines[best[0]:best[1]])


def dims_messages(page_text: str, device_type: str | None, pins: int | None, keys: list[str] | tuple[str, ...]) -> list[dict]:
    hint = ", ".join(x for x in (device_type or "", f"{pins} pins" if pins else "") if x) or "unknown"
    user = (f"Package: {hint}\n"
            f"Keys (report only those the page gives): {', '.join(keys)}\n"
            "Format: {\"units\": \"mm\" or \"inch\", \"<key>\": [min, nom, max], ...} with null for a value "
            "the page does not give; numbers as printed.\n\n"
            f"Page text:\n{prepare_text(page_text, 'dims')}")
    return [{"role": "system", "content": DIMS_SYSTEM}, {"role": "user", "content": user}]


def pins_messages(page_text: str, part: str | None, pins: int | None, package: str | None) -> list[dict]:
    hint = ", ".join(x for x in (part or "", package or "", f"{pins} pins" if pins else "") if x) or "unknown"
    user = (f"Part: {hint}\n"
            "Format: {\"pins\": [[\"<number>\", \"<name>\"], ...]}, one entry per pin number (expand ranges "
            "such as 4-6), names as printed without overbars.\n\n"
            f"Page text:\n{prepare_text(page_text, 'pins')}")
    return [{"role": "system", "content": PINS_SYSTEM}, {"role": "user", "content": user}]


def dims_answer(units: str, values: dict[str, list]) -> str:
    return json.dumps({"units": units, **values}, separators=(",", ":"))


def pins_answer(pins: list[tuple[str, str]]) -> str:
    return json.dumps({"pins": [list(p) for p in pins]}, separators=(",", ":"))


def _json_object(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the answer")
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("unterminated JSON object in the answer")


def parse_dims(answer: str) -> dict[str, dict[str, float | None]]:
    """-> {key: {"min":, "nom":, "max":}} in millimetres; unknown keys and bad values dropped."""
    obj = _json_object(answer)
    scale = 25.4 if str(obj.get("units", "mm")).lower().startswith("in") else 1.0
    out: dict[str, dict[str, float | None]] = {}
    for key in DIM_KEYS_ALL:
        v = obj.get(key)
        if not isinstance(v, list) or len(v) != 3:
            continue
        try:
            vals = [None if x is None else round(float(x) * scale, 4) for x in v]
        except (TypeError, ValueError):
            continue
        if all(x is None for x in vals) or any(x is not None and not 0 <= x < 200 for x in vals):
            continue
        out[key] = dict(zip(("min", "nom", "max"), vals))
    return out


def parse_pins(answer: str) -> list[tuple[str, str]]:
    obj = _json_object(answer)
    out = []
    seen = set()
    for item in obj.get("pins", []):
        if isinstance(item, (list, tuple)) and len(item) == 2:
            num, name = str(item[0]).strip(), str(item[1]).strip()
            if num and name and num not in seen:
                seen.add(num)
                out.append((num, name))
    return out


# ----------------------------------------------------------------------------- running it

@dataclass
class LocalModel:
    spec: str                      # path to .gguf, http://host:port, or ollama:<name>
    n_ctx: int = 4096
    _llm: object = None

    @classmethod
    def from_env(cls) -> "LocalModel | None":
        spec = os.environ.get("PCBAI_MODEL")
        return cls(spec) if spec else None

    def chat(self, messages: list[dict], max_tokens: int = 1024) -> str:
        if self.spec.startswith("ollama:"):
            body = {"model": self.spec.split(":", 1)[1], "messages": messages, "stream": False, "format": "json",
                    "options": {"temperature": 0, "num_ctx": self.n_ctx, "num_predict": max_tokens}}
            return self._post("http://127.0.0.1:11434/api/chat", body)["message"]["content"]
        if self.spec.startswith(("http://", "https://")):
            body = {"messages": messages, "temperature": 0, "max_tokens": max_tokens,
                    "response_format": {"type": "json_object"}}
            return self._post(self.spec.rstrip("/") + "/v1/chat/completions", body)["choices"][0]["message"]["content"]
        if self._llm is None:
            try:
                from llama_cpp import Llama
            except ImportError as exc:
                raise RuntimeError("pip install llama-cpp-python, or serve the model with llama-server/Ollama "
                                   "and set PCBAI_MODEL to its address") from exc
            if not Path(self.spec).exists():
                raise RuntimeError(f"model file not found: {self.spec}")
            self._llm = Llama(model_path=self.spec, n_ctx=self.n_ctx, n_threads=os.cpu_count(), verbose=False)
        res = self._llm.create_chat_completion(messages=messages, temperature=0, max_tokens=max_tokens,
                                               response_format={"type": "json_object"})
        return res["choices"][0]["message"]["content"]

    @staticmethod
    def _post(url: str, body: dict) -> dict:
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.loads(resp.read())

    def dimensions(self, page_text: str, device_type: str | None, pins: int | None,
                   keys: list[str] | tuple[str, ...] = DIM_KEYS_ALL) -> dict[str, dict[str, float | None]]:
        return parse_dims(self.chat(dims_messages(page_text, device_type, pins, keys)))

    def pin_table(self, page_text: str, part: str | None = None, pins: int | None = None,
                  package: str | None = None) -> list[tuple[str, str]]:
        return parse_pins(self.chat(pins_messages(page_text, part, pins, package), max_tokens=2048))


# ----------------------------------------------------------------------------- scoring

def _centre(d: dict) -> float | None:
    if d.get("nom") is not None:
        return d["nom"]
    vals = [v for v in (d.get("min"), d.get("max")) if v is not None]
    return sum(vals) / len(vals) if vals else None


def _close(a: float | None, b: float | None) -> bool:
    return a is not None and b is not None and abs(a - b) <= max(0.03, 0.03 * abs(b))


def new_report() -> dict:
    return {"dims": {"samples": 0, "parsed": 0, "keys": 0, "keys_right": 0, "keys_extra": 0},
            "pins": {"samples": 0, "parsed": 0, "pins": 0, "pins_right": 0, "tables_exact": 0}}


def score(report: dict, task: str, answer: str, reference: str) -> bool:
    """Add one model answer to the report; False if it could not be parsed. A dimension is right
    within 3% (0.03 mm minimum) of its centre value, a pin name if it matches ignoring case."""
    r = report[task]
    r["samples"] += 1
    try:
        if task == "dims":
            got, want = parse_dims(answer), parse_dims(reference)
            r["keys"] += len(want)
            r["keys_right"] += sum(1 for k, v in want.items() if k in got and _close(_centre(got[k]), _centre(v)))
            r["keys_extra"] += sum(1 for k in got if k not in want)
        else:
            got, want = dict(parse_pins(answer)), dict(parse_pins(reference))
            r["pins"] += len(want)
            right = sum(1 for n, nm in want.items() if got.get(n, "").upper() == nm.upper())
            r["pins_right"] += right
            r["tables_exact"] += int(right == len(want) and len(got) == len(want))
    except (ValueError, TypeError, AttributeError):
        if task == "dims":
            r["keys"] += len(parse_dims(reference))
        else:
            r["pins"] += len(parse_pins(reference))
        return False
    r["parsed"] += 1
    return True


def summary(report: dict) -> dict:
    d, p = report["dims"], report["pins"]
    return {"dims_key_accuracy": round(d["keys_right"] / d["keys"], 3) if d["keys"] else None,
            "dims_parsed": f"{d['parsed']}/{d['samples']}",
            "pins_name_accuracy": round(p["pins_right"] / p["pins"], 3) if p["pins"] else None,
            "pins_tables_exact": f"{p['tables_exact']}/{p['samples']}"}
