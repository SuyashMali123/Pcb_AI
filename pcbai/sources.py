"""Datasheet references ("size_source") in the generator's YAML.

Upstream uses several shapes: a free-text string (possibly with ``#page=N``),
a ``{url, page}`` dict, or a list of either. We normalise them to a list of
``{"url", "page"}`` references and a single text form the generator accepts.
"""

from __future__ import annotations

import re
from typing import Any

URL_RE = re.compile(r"https?://[^\s'\"<>,]+")
PAGE_RE = re.compile(r"#page=(\d+)")


def parse_sources(size_source: Any) -> tuple[list[dict[str, Any]], str]:
    """Return (refs, text). refs: [{"url": <no fragment>, "page": int | None}]."""
    if size_source is None:
        return [], ""
    items = size_source if isinstance(size_source, list) else [size_source]
    refs: list[dict[str, Any]] = []
    texts: list[str] = []
    seen: set[tuple[str, int | None]] = set()

    for item in items:
        page_hint: int | None = None
        if isinstance(item, dict):
            text = str(item.get("url", "")).strip()
            if isinstance(item.get("page"), int):
                page_hint = item["page"]
                if "#page=" not in text and URL_RE.search(text):
                    # attach the page to the first URL so the text form keeps it
                    first = URL_RE.search(text)
                    text = text[: first.end()] + f"#page={page_hint}" + text[first.end():]
        else:
            text = str(item).strip()
        if text:
            texts.append(text)

        for match in URL_RE.finditer(text):
            raw = match.group(0).rstrip(".;)/")
            page_match = PAGE_RE.search(raw)
            page = int(page_match.group(1)) if page_match else page_hint
            url = raw.split("#", 1)[0].rstrip("/")
            key = (url, page)
            if url and key not in seen:
                seen.add(key)
                refs.append({"url": url, "page": page})
            page_hint = None  # an explicit page only belongs to the first URL

    return refs, ", ".join(texts)
