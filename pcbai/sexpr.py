"""Minimal S-expression reader/writer for KiCad files.

Lists are Python lists; atoms are Sym (bare words), str (quoted strings), int/float.
The writer formats like KiCad (tab indentation, one child list per line), so the
files diff cleanly against what KiCad itself saves.
"""

from __future__ import annotations

import re
from typing import Any


class Sym(str):
    """A bare (unquoted) atom such as `pin`, `yes` or `power_in`."""

    __slots__ = ()


TOKEN_RE = re.compile(r'\s*(?:(\()|(\))|"((?:[^"\\]|\\.)*)"|([^\s()"]+))', re.S)


def _fmt_num(v: float) -> str:
    if isinstance(v, bool):
        raise TypeError("booleans are not KiCad atoms; use Sym('yes') / Sym('no')")
    if isinstance(v, int):
        return str(v)
    s = f"{v:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _atom(v: Any) -> str:
    if isinstance(v, Sym):
        return str(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'
    if isinstance(v, (int, float)):
        return _fmt_num(v)
    raise TypeError(f"cannot write {type(v).__name__} as an S-expression atom")


def dumps(node: list, indent: int = 0) -> str:
    """Write a node. Lists whose children are all atoms stay on one line."""
    pad = "\t" * indent
    atoms = [c for c in node if not isinstance(c, list)]
    kids = [c for c in node if isinstance(c, list)]
    head = pad + "(" + " ".join(_atom(a) for a in atoms)
    if not kids:
        return head + ")"
    # short "leaf-ish" lists such as (at 0 0 0) or (font (size 1 1)) stay inline
    if all(not any(isinstance(g, list) for g in k) for k in kids) and len(kids) <= 1 and len(head) < 60:
        return head + " " + " ".join(dumps(k).strip() for k in kids) + ")"
    lines = [head]
    lines += [dumps(k, indent + 1) for k in kids]
    lines.append(pad + ")")
    return "\n".join(lines)


def loads(text: str) -> list:
    """Parse one top-level S-expression."""
    stack: list[list] = []
    result: list | None = None
    pos = 0
    while pos < len(text):
        m = TOKEN_RE.match(text, pos)
        if not m or m.end() == pos:
            if text[pos:].strip():
                raise ValueError(f"unexpected text at offset {pos}: {text[pos:pos + 20]!r}")
            break
        pos = m.end()
        open_, close, quoted, bare = m.groups()
        if open_:
            stack.append([])
        elif close:
            if not stack:
                raise ValueError(f"unbalanced ')' at offset {pos}")
            done = stack.pop()
            if stack:
                stack[-1].append(done)
            else:
                result = done
        elif quoted is not None:
            stack[-1].append(re.sub(r"\\(.)", lambda mm: "\n" if mm.group(1) == "n" else mm.group(1), quoted))
        else:
            try:
                stack[-1].append(int(bare))
            except ValueError:
                try:
                    stack[-1].append(float(bare))
                except ValueError:
                    stack[-1].append(Sym(bare))
    if stack or result is None:
        raise ValueError("unbalanced S-expression")
    return result


def find_all(node: list, key: str) -> list[list]:
    """Direct children lists whose first atom is `key`."""
    return [c for c in node if isinstance(c, list) and c and c[0] == key]


def find(node: list, key: str) -> list | None:
    hits = find_all(node, key)
    return hits[0] if hits else None


def walk(node: list, key: str):
    """All descendant lists (any depth) whose first atom is `key`."""
    for c in node:
        if isinstance(c, list):
            if c and c[0] == key:
                yield c
            yield from walk(c, key)
