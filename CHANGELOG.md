# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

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
