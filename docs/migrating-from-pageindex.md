# Migrating from pageindex

glosa is a slim, local-only rewrite of pageindex 0.8.13's local mode. Method
names and arguments are kept, and the return values are plain and snake_case:

| pageindex | glosa |
|---|---|
| `from pageindex import PageIndexClient` | `from glosa import GlosaClient` |
| `import pageindex.utils as utils` | `from glosa import utils` |
| `PageIndexClient(index={"backend": {"api_base": ...}})` | the same (`api_base` and `base_url` are both accepted) |
| flat keywords `PageIndexClient(model=, index_model=, chat_model=, storage_path=, index_backend=, chat_backend=)`, `index="model-name"` | dicts only: `GlosaClient(index={"model", "storage_path", "backend"}, chat={"model", "backend"})` |
| backend keys `extra_headers`, `api_version` (LiteLLM) | `headers`; put `api-version` in the `base_url` query (see the [Azure example](configuration.md#azure-openai)) |
| model names with a LiteLLM provider prefix (`"openai/gpt-4.1"`) | drop the prefix: names are sent verbatim to your OpenAI-compatible server |
| `submit_document(...)["doc_id"]`, ids `pi-...` | the same, ids `gl-...` |
| `get_document(id)["pageNum"]`, `["createdAt"]`, `["status"]` | `["page_count"]`, `["created_at"]` (always complete) plus `mode` and `toc_source` |
| `list_documents(limit=...)["documents"]` | the same, with `get_document`'s fields (no `pageNum`, `createdAt`, `status`, `folderId`, `path`) |
| `submit_document(..., wait=True)`, `wait_document(id)` | not needed: `submit_document` returns when the document is indexed |
| `client.chat_completions(..., enable_citations=True)` | `client.chat(..., protocol="chat_completions", citations=True)` |
| `get_tree(id, ...)["result"]` (text included by default) | `get_tree(id, ...)` returns the list, text only with `include_text=True` |
| `get_outline(id)["result"]["outline"]`, `outline_structure="flat"` | `get_outline(id)`, `flat=True` |
| `delete_document(id)` returns `{"message": ...}` | returns `True` |
| `get_citations(...)`: `c["document"]` | `c["doc"]` |
| `resolve_citations(...)` anchors `pageindex-citation-NN` | `glosa-citation-NN` |
| `as_openai_tools()` returns OpenAI Agents SDK `FunctionTool`s | plain Chat Completions tool dicts, run with `call_tool(name, args)` |
| `openai_agent_config`, `as_anthropic_tools`, `anthropic_runner_config`, `as_claude_mcp`, `claude_agent_config`, `as_openai_tools(hosted=)` | not available: use `agent_tools()` (typed functions for any framework) or `as_openai_tools()` + `call_tool()` |
| `page_index`, `page_index_main`, `page_index_flash`, `optimize_tree` | `submit_document(path, mode=...)`, then `get_tree(doc_id)` |
| `md_to_tree(...)` (async) | synchronous |
| `md_to_tree`: parent nodes get `prefix_summary`, leaves `summary` | every node gets `summary` |
| `md_to_tree(if_add_node_id="no")` still returned ids `"0001"`, ... | no `node_id` keys; `"yes"` gives the same preorder ids `"0000"`, ... |
| `md_to_tree(if_add_doc_description="yes")` was ignored without summaries | always writes `doc_description` (one model call) |
| `PageIndexAPIError` | `GlosaError` and its subclasses; `DocumentRejected.reason` says why a PDF was refused |
| folders, collections, cloud APIs, `protocol="responses"`/`"messages"`, box citations | not available |

## Bring your library

```python
client = GlosaClient(index={"storage_path": "./.glosa"})
report = client.import_pageindex("./.pageindex")      # pageindex's storage_path
print(len(report["imported"]), report["skipped"], report["failed"])
```

This copies outlines, summaries, page texts, names, metadata and creation times. It
needs neither the PDFs nor a model, only reads the pageindex folder, and can be run
again: documents that are already here are skipped (and one you deleted here since comes
back). An id `pi-<hex>` becomes
`gl-<hex>`, so ids you stored elsewhere can be changed the same way.

## Outlines and page text

The flash engine is a port of pageindex's layout engine. On the test corpus its
outlines match those of pageindex's flash mode run with PDFium only, with one deliberate
exception. For a PDF with
bookmarks, glosa matches each detected heading against every bookmark that
starts on its page or the page before. pageindex compares it with the last
bookmark only, so where several sections start on one page (as in most
papers), or a bookmark targets the page before its numbered heading, it
files headings under the wrong bookmark as duplicates. "Attention Is All You
Need", for example, gets 38 outline nodes from pageindex and its actual 24
from glosa.

glosa does not use PyPDF2, so pageindex's PyPDF2 text-repair layer is gone.
Run with and without it, pageindex gives the same tree for 18 of 22 cases
(11 test PDFs, with and without embedded TOCs). Of the other 4, two keep the
top of A4 pages that stock pageindex clips, and two (deepseek-r1) differ
because of math glyphs that PDFium alone drops.

Page texts come from PDFium in glosa and from PyPDF2 in pageindex. Both keep a table row
on one line. On the 24 public PDFs of the benchmark (2,894 pages) they hold the same words
on 2,667 pages. What only pageindex has on the others are names of glyphs, such as
`/zero.tab` or `/uni0000001b`, and words joined across a line end ("HANDBOOKTable"). What
only glosa has are mostly the labels of charts and formulas. To repeat the comparison, run
[`scripts/bench_answers.py`](../scripts/bench_answers.py) with `texts`.

## Speed

Seconds to index a PDF in flash mode with the default settings, on one machine and with a
local mock server that answers every request after one second (median of 3 runs, 2 for
deepseek-r1):

| PDF | glosa 0.3.0 | glosa 0.2.0 | pageindex |
|---|---|---|---|
| GPT-4 technical report, 100 pages | 10.1 | 12.9 | 13.0 |
| US Constitution, 85 pages | 10.6 | 15.3 | 11.7 |
| deepseek-r1, 86 pages | 10.5 | 14.3 | 14.4 |

glosa reads the PDF faster. The part with model calls takes about as long in both tools:
5.1 and 5.2 seconds for the first, 6.1 and 6.3 for the last. For the US Constitution it is
slower in glosa (5.2 against 4.2 seconds), because pageindex sends more requests at once.
Raise `index.summary_concurrency` (16) if your server can take more.

## Memory

Memory on the same machine (Windows 11, Python 3.13): a pageindex client
idled at about 256 MB, and its flash parse of deepseek-r1.pdf peaked at 128 MB
with one worker, or about 1.35 GB across its default 16 worker processes.
glosa's client with library reads peaks at 22.5 MB, its flash parse at 66.0 MB
(always in-process), and a full submit, model calls included, at 72.0 MB
(see [Memory](memory.md)).
