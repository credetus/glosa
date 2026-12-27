# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## 0.3.0 - unreleased

**Index your flash documents again.** 0.2.0 stored each table cell on a line of its own,
so rows could not be read back; documents stored by it keep that text.
`client.get_document(doc_id)["indexed_by"]` is `None` for them. Both versions can use the
same library.

### Added

- `submit_document` and `get_document` report what a document lost: pages without text (unreadable, pictures
  only, blank), pages that were cut, pages whose headings may be missing, damaged parts
  of the PDF, and the glosa version that indexed it. The chat model is told when a page
  it reads is empty or cut.
- `DocumentRejected.reason` says why a PDF was refused, so a caller can tell a scan
  (`"no_text"`) from a file that standard mode may index (`"no_structure"`).
- `GlosaClient.import_pageindex(storage_path)` copies a local pageindex library, without
  the PDFs or a model.

### Changed

- Flash mode stores and summarizes the plain page text, in which a table row stays one
  line.
- Summaries are written while the outline is still being refined, and 16 model calls run
  at once instead of 8 (`index.summary_concurrency`). Indexing three PDFs of 85 to 100
  pages took 22 to 31% less time than with 0.2.0 when every reply took one second.
- Summaries ask the model not to think (`reasoning_effort="none"`), and chats send a
  `prompt_cache_key`, as pageindex does. A server that refuses a field is asked again
  without it, and your own settings win.

### Fixed

- Time limits: an exception raised by a signal handler, such as Celery's
  `SoftTimeLimitExceeded`, was swallowed when it arrived while a page was read or a tool
  ran. The page was stored empty and the task ran on.
- An error or a time limit during indexing no longer waits for the model calls under way,
  and no thread is left waiting. A refused API key ends the run at once.
- Standard mode: when the model refuses a group of pages, it is asked again for smaller
  groups instead of losing their headings, and misplaced headings are searched over more
  pages.
- Long sections are divided up to their last page; only their first pages were looked at.
- Text that a PDF prints but marks as a blank is read. Some tagged PDFs give whole
  paragraphs a replacement text that is only a tab, and PDFium then returns the tab: one
  document in the benchmark lost paragraphs on 47 of its 142 pages this way.
- Headings printed over several lines or numbered as in an appendix ("B.3.1.") are found
  in the text again, so a section's summary is no longer made from its neighbours' text.
- Turned (landscape) pages are laid out the way they are shown.
- A page too complex for the layout engine keeps its text instead of failing the document
  or being stored empty.
- PDFium's marker for a hyphen at a line end (U+FFFE) becomes `-` in both modes.
- A local model server that answers one request at a time no longer fails a document with
  timeouts: after a timeout, glosa sends it half as many requests at once, unless other
  replies came quickly meanwhile.
- A process forked while another thread reads a PDF or the library no longer hangs or
  loses documents.
- Two clients of one library in the same process no longer break it for a second process
  that writes ("disk I/O error"), on Linux and other POSIX systems.
- What a call interrupted by a time limit or Ctrl-C leaves behind no longer closes the
  database connection of a later call ("Cannot operate on a closed database").
- A user's field that a server refuses is still left out from then on, but now with a
  warning in the log.

## 0.2.0 - 2026-12-18

A restart of the `glosa` package: a slim, local-only, memory-lean rewrite of
pageindex 0.8.13's local mode for OpenAI-compatible LLM servers. Earlier
`glosa` releases are unrelated to this code base.

### Added

- `GlosaClient`: index PDFs into a local SQLite library and chat over them.
  - `submit_document` in flash mode (outline from the PDF's layout and
    bookmarks, then model refinement and summaries) or standard mode (outline
    built by the model).
  - Library reads: `list_documents`, `get_document`, `get_document_id`,
    `delete_document`, `get_tree`, `get_document_structure`, `get_outline`
    (text or JSON, hierarchical or flat) and `get_page_content`. Reads touch
    only the pages they need.
  - `chat` with a native Chat Completions tool loop: answer strings,
    `ChatStream` (text view and typed `.events`), and
    `protocol="chat_completions"` envelopes and chunk streams with replayable
    `messages`.
  - Citations: `citations=True` (`<cite doc= page=/>` tags) or `"markdown"`,
    plus `get_citations` and `resolve_citations`.
  - Bring-your-own-agent helpers: `agent_tools`, `as_openai_tools` (plain
    Chat Completions tool dicts), `call_tool`, `agent_instructions`,
    `citation_prompt` and `document_context`. All are scope-aware through `doc_id`.
- `md_to_tree` (synchronous) for Markdown heading trees, with optional summaries.
- `glosa.utils`: `print_tree`, `print_wrapped` and tree lookup helpers.
- Resource limits (`limits=`) for files, pages, metadata, responses, SSE
  lines, tool arguments, bookmarks and titles.
- `scripts/bench_memory.py` (peak memory per scenario) and
  `scripts/live_smoke.py` (end-to-end check against a real server).

### Changed compared with pageindex 0.8.13

- Runtime dependencies are only `httpx` and `pypdfium2`. LiteLLM, the
  OpenAI Agents SDK, PyPDF2, asyncio bridges and worker processes are gone.
- PDFs are parsed once, by PDFium, in-process. The stored page text is the
  flash engine's own text. Without PyPDF2's text repair, PDFium's U+0002
  line-end hyphen marker becomes `-` (pageindex's own pre-PyPDF2 rule).
- `import glosa` and client construction load no third-party modules; httpx
  loads on the first model request, after a PDF is parsed.
  Indexing an 86-page PDF peaks at about 68 MB, compared with about 1.35 GB.
- Standard mode reads long PDFs in runs of 32 pages from fresh copies, so
  PDFium's page cache stays small (a 1000-page text pass: 156 MB to 57 MB).
  Request bodies are released as soon as each request ends, instead of
  waiting for a garbage collection.
- Flash outlines of PDFs with bookmarks match each detected heading against
  every bookmark that starts on its page or the page before, and accept a
  section number in front of a bookmark's title on the page before.
  pageindex compared it with the last bookmark only, so where several
  sections start on one page (as in most papers), or a bookmark targets the
  page before its numbered heading, it filed headings under the wrong
  bookmark as duplicates. "Attention Is All You Need" had 38 outline nodes
  and now has the paper's 24; the DeepSeek-V3 report goes from 88 to 63.
- Return values are plain and snake_case, without cloud envelopes. Document ids
  are `gl-<32 hex>`. `delete_document` returns `True`. `get_tree` returns the
  node list and includes text only on request.
- Model names are sent to the server verbatim.
- The environment is never written, and `.env` files are never loaded.

### Security

- Secrets are redacted from `repr`, errors and glosa's logs. Request bodies
  and document text are never logged.
- http(s) base URLs only. Redirects are not followed, and reserved request
  fields cannot be overridden through `extra_body`.
- Untrusted input (PDFs, metadata, ids, tool arguments, model output) is
  validated and bounded before use. Password-protected PDFs are refused.
- Document management tools are opt-in, and the built-in chat never offers them.
- A chat backend on another server (scheme, host or port) never inherits the
  index backend's `api_key` or `headers`.
- Each request attempt has a wall-clock limit (`backend.total_timeout`, 1800 s).
- Response caps apply after decompression; only one gzip or deflate layer is
  accepted. Unknown streamed reply fields count against the response cap.
- PDF text extraction has document-wide budgets (`limits.max_total_chars`,
  `limits.max_parse_seconds`), and `max_page_chars` defaults to 100,000.
- One chat answer runs at most 32 tool calls per turn and 2,000,000 characters
  of tool output.
