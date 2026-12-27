# Memory

Peak working set of fresh processes, measured with
[`scripts/bench_memory.py`](../scripts/bench_memory.py)
against a local mock model server (Windows 11, Python 3.13, glosa 0.3.0, PDF:
deepseek-r1.pdf, 86 pages; median of 3 runs):

| Scenario | Peak | Over bare Python |
|---|---|---|
| Bare Python | 15.1 MB | |
| `import glosa` | 15.8 MB | +0.7 MB |
| Client + list / get / structure / outline / pages / tree with text | 22.5 MB | +7.4 MB |
| Chat with two tool calls, then a streamed chat | 34.3 MB | +19.1 MB |
| Flash parse of the PDF, no model | 66.0 MB | +50.9 MB |
| Full flash `submit_document` (parse, refine, summarize, store) | 72.0 MB | +56.8 MB |

How glosa stays small:

- Every heavy import is lazy. httpx loads on the first model call, PDFium and the
  flash engine on the first submit, and SQLite on the first library call.
- PDFs are opened by path, not read into memory. The PDF engine releases the
  document as soon as its pages are read, and the parse graph is dropped before
  the first model call.
- Pages are stored and read one by one. `get_tree(include_text=True)` and the
  tools read only the pages they need.
- Concurrency uses bounded thread pools, with no asyncio and no background threads.

For a comparison with pageindex on the same machine, see
[Migrating from pageindex](migrating-from-pageindex.md).
