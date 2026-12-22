"""Local knowledge index for retrieval (RAG).

Documents in knowledge/ (PDF, Markdown, text) are split into chunks and stored
in a SQLite FTS5 full-text index ranked with BM25. No ML model, no server:
it runs on any laptop and every hit carries its source file and page, so the
design assistant can cite where a rule came from.

An embedding-based re-ranker can be layered on later without changing the
ingest format.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_SUFFIXES = {".pdf", ".md", ".markdown", ".txt"}
CHUNK_CHARS = 1200
CHUNK_OVERLAP = 200

SCHEMA = """
CREATE TABLE IF NOT EXISTS docs (
    path    TEXT PRIMARY KEY,
    sha256  TEXT NOT NULL,
    chunks  INTEGER NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(
    text,
    heading,
    path UNINDEXED,
    page UNINDEXED,
    tokenize = 'porter unicode61'
);
"""


@dataclass
class Hit:
    path: str
    page: int | None
    heading: str
    text: str
    score: float

    def cite(self) -> str:
        return f"{self.path}" + (f" p.{self.page}" if self.page else "")


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    return conn


def split_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split on paragraph boundaries into chunks of about `size` chars with overlap."""
    text = re.sub(r"[ \t]+", " ", text)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        while len(para) > size:  # a single huge paragraph: hard-wrap it
            if current:
                chunks.append(current)
                current = ""
            chunks.append(para[:size])
            para = para[size - overlap:]
        if current and len(current) + len(para) + 2 > size:
            chunks.append(current)
            current = current[-overlap:] + "\n\n" + para if overlap else para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        chunks.append(current)
    return chunks


def read_markdown(path: Path) -> list[tuple[int | None, str, str]]:
    """Return (page, heading, chunk) triples; headings come from '#' lines."""
    out: list[tuple[int | None, str, str]] = []
    heading = ""
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            out.extend((None, heading, c) for c in split_text(body))
        buf.clear()

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.match(r"^#{1,6}\s+(.*)", line)
        if match:
            flush()
            heading = match.group(1).strip()
        else:
            buf.append(line)
    flush()
    return out


def read_pdf(path: Path) -> list[tuple[int | None, str, str]]:
    from pypdf import PdfReader  # imported lazily so Markdown-only use needs no pypdf

    out: list[tuple[int | None, str, str]] = []
    reader = PdfReader(str(path))
    for number, page in enumerate(reader.pages, 1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # malformed pages are common in old datasheets
            print(f"warn: {path} p.{number}: {exc}", file=sys.stderr)
            continue
        out.extend((number, "", c) for c in split_text(text))
    return out


def read_document(path: Path) -> list[tuple[int | None, str, str]]:
    if path.suffix.lower() == ".pdf":
        return read_pdf(path)
    return read_markdown(path)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ingest(conn: sqlite3.Connection, root: Path) -> dict[str, int]:
    """Index new/changed files under root and drop files that disappeared."""
    stats = {"added": 0, "updated": 0, "unchanged": 0, "removed": 0, "failed": 0, "chunks": 0}
    known = dict(conn.execute("SELECT path, sha256 FROM docs"))
    present: set[str] = set()

    for path in sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES):
        if path.name.lower() == "readme.md" and path.parent == root:
            continue  # the folder's own instructions are not knowledge
        rel = path.relative_to(root).as_posix()
        present.add(rel)
        digest = file_sha256(path)
        if known.get(rel) == digest:
            stats["unchanged"] += 1
            continue
        try:
            pieces = read_document(path)
        except Exception as exc:
            print(f"warn: skipping {rel}: {exc}", file=sys.stderr)
            stats["failed"] += 1
            continue
        with conn:
            conn.execute("DELETE FROM chunks WHERE path = ?", (rel,))
            conn.executemany(
                "INSERT INTO chunks (text, heading, path, page) VALUES (?, ?, ?, ?)",
                [(text, heading, rel, page) for page, heading, text in pieces],
            )
            conn.execute("INSERT OR REPLACE INTO docs (path, sha256, chunks) VALUES (?, ?, ?)",
                         (rel, digest, len(pieces)))
        stats["updated" if rel in known else "added"] += 1
        stats["chunks"] += len(pieces)

    for rel in set(known) - present:
        with conn:
            conn.execute("DELETE FROM chunks WHERE path = ?", (rel,))
            conn.execute("DELETE FROM docs WHERE path = ?", (rel,))
        stats["removed"] += 1
    return stats


def to_fts_query(query: str) -> str:
    """Turn free text into a safe FTS5 query: quoted terms joined with OR (BM25 ranks)."""
    terms = re.findall(r"[\w.+-]+", query, flags=re.UNICODE)
    terms = [t.replace('"', "") for t in terms if len(t) > 1]
    return " OR ".join(f'"{t}"' for t in terms)


def search(conn: sqlite3.Connection, query: str, k: int = 5) -> list[Hit]:
    fts = to_fts_query(query)
    if not fts:
        return []
    rows = conn.execute(
        "SELECT path, page, heading, text, bm25(chunks, 1.0, 2.0) AS score "
        "FROM chunks WHERE chunks MATCH ? ORDER BY score LIMIT ?",
        (fts, k),
    ).fetchall()
    return [Hit(path, page, heading or "", text, score) for path, page, heading, text, score in rows]
