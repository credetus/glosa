# Security model

glosa treats PDFs, their text, titles and metadata, model output and tool
arguments as **untrusted**:

- **Secrets**: the API key, header values and URL query values never appear in
  `repr()`, exception messages or glosa's logs. Request bodies and document
  text are never logged. Note that httpx's own INFO log line shows the
  request URL, so put credentials in `api_key` or `headers`, not in the URL.
- **Transport**: http(s) base URLs only, credentials embedded in the URL are refused,
  redirects are never followed, and each request attempt has a wall-clock limit
  (`total_timeout`). Response sizes are capped after decompression: glosa asks
  for uncompressed replies and accepts at most one gzip or deflate layer (any
  other `Content-Encoding` is refused), so a compressed reply cannot expand past
  the cap. Unknown fields in a streamed reply count against the same cap, and
  at most 32 of them (nested at most 4 levels deep) are kept to send back. A
  chat backend on another server never inherits the index backend's `api_key`
  or `headers`.
- **Input bounds**: files, pages, page text, metadata (size, depth, finite
  numbers, string keys), bookmarks, titles, tool arguments and SSE lines all
  have limits (see [`limits`](configuration.md#limits)). PDFs that need a password are refused. A bad
  input fails before any model call. A PDF is also refused, before any model
  call, when its text passes `max_total_chars` ("the PDF is too large or
  complex to parse: more than N characters") or parsing passes
  `max_parse_seconds` ("parsing the PDF took longer than max_parse_seconds"),
  so a small file whose pages all repeat one huge content stream cannot run
  for hours.
- **Untrusted PDFs**: PDFium builds a page's whole text layer before glosa can
  measure it (roughly 170 bytes per glyph), so one crafted page can still take
  gigabytes. Flash memory also grows with the document, about 0.25 MB per page.
  If you index PDFs from untrusted sources, run indexing in a worker process
  with an OS memory limit (a container limit, a job object, or `ulimit -v`).
- **Ids and SQL**: document ids are checked against a strict pattern before
  use, and all SQL is parametrized.
- **Prompt injection**: titles are cleaned of control and bidi characters,
  document content reaches the model only as tool output, and the system prompt
  tells it to treat that content as data. The tools enforce the `doc_id` scope
  themselves, so documents outside the scope look missing. `remove_document`
  is off unless you opt in, and the built-in chat never offers it. One answer
  runs at most 32 tool calls per model turn and adds at most 2,000,000
  characters of tool output, so a misbehaving model cannot grow the
  conversation without bound.
- **No ambient configuration**: glosa reads only the four `OPENAI_*`
  variables, never writes the environment and never opens `.env` files. httpx
  honours the standard proxy and CA variables (`HTTPS_PROXY`, `NO_PROXY`,
  `SSL_CERT_FILE` and so on).
