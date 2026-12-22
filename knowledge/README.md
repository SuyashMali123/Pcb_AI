# knowledge/

Documents the assistant consults on every design (retrieval, "RAG").
Everything in this folder except this README is git-ignored, so company design
rules and vendor PDFs never reach the public repository.

Supported: `.pdf`, `.md`, `.txt`. Suggested layout:

```
knowledge/
├── appnotes/      manufacturer application notes and layout guides (PDF)
├── rules/         your own design rules, one Markdown file per topic
├── fab/           fab capabilities: min trace/space, drill, stackups (e.g. jlcpcb_4layer.md)
└── checklists/    EMC, creepage, DFM, test-point checklists
```

After adding, changing or deleting files:

```bash
python -m rag ingest                                   # only new/changed files are re-read
python -m rag search "USB-C CC pull-down resistor value"
```

Markdown `#` headings become section titles in search results, so short,
well-headed rule files retrieve best.
