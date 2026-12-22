"""Tests for the local knowledge index. Run: python -m unittest -v"""

import tempfile
import unittest
from pathlib import Path

from rag.store import connect, ingest, search, split_text, to_fts_query


class SplitTextTest(unittest.TestCase):
    def test_short_text_is_one_chunk(self):
        self.assertEqual(split_text("one\n\ntwo"), ["one\n\ntwo"])

    def test_long_text_is_split_with_bounded_size(self):
        text = "\n\n".join(f"paragraph {i} " + "x" * 300 for i in range(20))
        chunks = split_text(text, size=1000, overlap=100)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(len(c) <= 1000 + 400 for c in chunks))

    def test_giant_paragraph_is_hard_wrapped(self):
        chunks = split_text("y" * 5000, size=1000, overlap=100)
        self.assertTrue(all(len(c) <= 1000 for c in chunks))


class QueryTest(unittest.TestCase):
    def test_fts_query_is_quoted_and_safe(self):
        self.assertEqual(to_fts_query('USB-C "CC" resistor; DROP'),
                         '"USB-C" OR "CC" OR "resistor" OR "DROP"')
        self.assertEqual(to_fts_query("?!"), "")


class IngestSearchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.kb = root / "knowledge"
        (self.kb / "rules").mkdir(parents=True)
        (self.kb / "README.md").write_text("# How to use this folder\nnot knowledge")
        (self.kb / "rules" / "layout.md").write_text(
            "# Buck converter\nKeep the input capacitor, switch node and diode loop as small "
            "as possible.\n\n# USB-C\nUse 5.1k pull-down resistors on CC1 and CC2 for a sink.\n"
        )
        self.conn = connect(root / "index.sqlite")

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    def test_ingest_search_and_reingest(self):
        stats = ingest(self.conn, self.kb)
        self.assertEqual((stats["added"], stats["chunks"]), (1, 2))

        hits = search(self.conn, "pull-down resistor on CC pins")
        self.assertEqual(hits[0].heading, "USB-C")
        self.assertEqual(hits[0].path, "rules/layout.md")
        self.assertEqual(search(self.conn, "folder knowledge"), [])  # README skipped

        self.assertEqual(ingest(self.conn, self.kb)["unchanged"], 1)

        (self.kb / "rules" / "layout.md").unlink()
        self.assertEqual(ingest(self.conn, self.kb)["removed"], 1)
        self.assertEqual(search(self.conn, "buck"), [])


if __name__ == "__main__":
    unittest.main()
