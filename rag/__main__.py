"""Command line for the knowledge index.

    python -m rag ingest                       # index knowledge/ (re-run after adding files)
    python -m rag search "buck converter layout loop" -k 5
    python -m rag ingest --knowledge-dir data/raw/datasheets --db rag_index/datasheets.sqlite
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

from rag.store import connect, ingest, search

DEFAULT_DB = Path("rag_index/knowledge.sqlite")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag", description="Local knowledge index")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="index new or changed documents")
    p_ingest.add_argument("--knowledge-dir", type=Path, default=Path("knowledge"))

    p_search = sub.add_parser("search", help="find passages relevant to a question")
    p_search.add_argument("query")
    p_search.add_argument("-k", type=int, default=5)

    args = parser.parse_args(argv)
    conn = connect(args.db)

    if args.command == "ingest":
        if not args.knowledge_dir.is_dir():
            parser.error(f"no such folder: {args.knowledge_dir}")
        stats = ingest(conn, args.knowledge_dir)
        print(", ".join(f"{k}={v}" for k, v in stats.items()))
        return 0

    hits = search(conn, args.query, args.k)
    if not hits:
        print("no matches")
    for i, hit in enumerate(hits, 1):
        title = f" — {hit.heading}" if hit.heading else ""
        print(f"[{i}] {hit.cite()}{title}  (score {hit.score:.2f})")
        print(textwrap.indent(textwrap.shorten(hit.text.replace("\n", " "), 400), "    "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
