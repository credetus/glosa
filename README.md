# glosa

[![PyPI](https://img.shields.io/pypi/v/glosa)](https://pypi.org/project/glosa/)
[![Python](https://img.shields.io/pypi/pyversions/glosa)](https://pypi.org/project/glosa/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/credetus/glosa/blob/main/LICENSE)

**Chat with your PDFs using any OpenAI-compatible model. No embeddings, no
vector database, no chunking.**

glosa builds a table of contents for each PDF, with a short summary of every
section. To answer a question, the model works through that outline the way
you would use a book: it picks the right sections, reads those pages, and
answers with page citations.

```bash
pip install glosa
```

```python
from glosa import GlosaClient

client = GlosaClient(index={"model": "gpt-4.1-mini"})   # uses OPENAI_API_KEY

doc_id = client.submit_document("attention.pdf")["doc_id"]
print(client.chat("What is multi-head attention, and why use it?", doc_id=doc_id))
```

That's the whole setup. The example PDF is "Attention Is All You Need",
saved from <https://arxiv.org/pdf/1706.03762> as `attention.pdf`. Indexed
documents are kept in a local library (`./.glosa`), so next time look one up
with `client.get_document_id("attention.pdf")` instead of indexing it again.

## Why glosa

- **No vector pipeline.** No embedding model, no vector store, no chunk sizes
  to tune. Sections stay whole, so the model reads them in context.
- **Answers you can check.** Ask for citations and each claim points to the
  page it came from.
- **Tables stay readable, and gaps are reported.** A table row is stored as one line.
  Pages without text, such as scans, are listed for each document, and the model is told
  about them.
- **Your choice of model.** OpenAI, Azure OpenAI, OpenRouter, or a local model
  through Ollama, LM Studio, vLLM or llama.cpp.
- **Fast indexing.** The outline comes from the PDF's own layout and
  bookmarks. The model only refines it and writes the summaries.
- **Small and local.** Two dependencies, one SQLite file, no telemetry and no
  services to run. Indexing an 86-page paper peaks at about 72 MB of memory.
- **Fits your agent.** The document tools are available as Chat Completions
  tool definitions or as plain Python functions.

## What glosa finds

This is the outline glosa reads from the paper's bookmarks and page layout,
before any model call:

```text
attention.pdf  (15 pages)
├── Abstract                                         p.1-2
├── Introduction                                     p.2
├── Background                                       p.2
├── Model Architecture                               p.2-6
│   ├── Encoder and Decoder Stacks                   p.3
│   ├── Attention                                    p.3-5
│   │   ├── Scaled Dot-Product Attention             p.4
│   │   ├── Multi-Head Attention                     p.4-5
│   │   └── Applications of Attention in our Model   p.5
│   ├── Position-wise Feed-Forward Networks          p.5
│   ├── Embeddings and Softmax                       p.5-6
│   └── Positional Encoding                          p.6
├── Why Self-Attention                               p.6-7
├── Training                                         p.7-8
│   ├── Training Data and Batching                   p.7
│   ├── Hardware and Schedule                        p.7
│   ├── Optimizer                                    p.7
│   └── Regularization                               p.7-8
├── Results                                          p.8-10
│   ├── Machine Translation                          p.8
│   ├── Model Variations                             p.8-9
│   └── English Constituency Parsing                 p.9-10
└── Conclusion                                       p.10-15
    └── References                                   p.10-15
```

glosa then groups short sections that share a page, and the model writes a
summary of each part. When you ask a question, the model reads this outline,
opens only the pages it needs, and answers from them.

## Use a local model

Point `base_url` at any server that speaks the Chat Completions API:

```python
client = GlosaClient(index={
    "model": "qwen3:8b",
    "backend": {"base_url": "http://localhost:11434/v1"},   # Ollama
})
```

The model that answers questions needs tool calling. You can also use a small
model for indexing and a stronger one for answers:
`GlosaClient(index={"model": ...}, chat={"model": ...})`.

## Cite pages

```python
answer = client.chat("What hardware was the model trained on?", doc_id=doc_id, citations=True)
print(client.resolve_citations(answer)["answer"])   # "... 8 NVIDIA P100 GPUs [[1]](#glosa-citation-01)."
print(client.get_citations(answer))                 # [{"doc": "attention.pdf", "page": 7, ...}]
```

## Stream the answer

```python
for piece in client.chat("Summarize the training setup", doc_id=doc_id, stream=True, show_process=False):
    print(piece, end="", flush=True)
```

Leave out `doc_id` to ask across the whole library.

## Bring your own agent

Give your agent the same document tools the built-in chat uses:

```python
tools = client.as_openai_tools()          # Chat Completions tool definitions
system_prompt = client.agent_instructions()

# when the model calls a tool:
output = client.call_tool(call.function.name, call.function.arguments)
```

`client.agent_tools()` returns the same tools as typed Python functions for
frameworks such as Strands Agents. See the
[usage guide](https://github.com/credetus/glosa/blob/main/docs/guide.md#bring-your-own-agent)
for a complete loop.

## Documentation

- [Usage guide](https://github.com/credetus/glosa/blob/main/docs/guide.md):
  indexing modes, streaming events, follow-up turns, citations, agents and
  Markdown files.
- [Configuration](https://github.com/credetus/glosa/blob/main/docs/configuration.md):
  models, servers, Azure OpenAI, environment variables, timeouts, limits and
  storage.
- [API reference](https://github.com/credetus/glosa/blob/main/docs/api.md):
  every method, return value and error.
- [Security model](https://github.com/credetus/glosa/blob/main/docs/security.md)
  and [memory use](https://github.com/credetus/glosa/blob/main/docs/memory.md).
- Coming from pageindex? glosa keeps its method names, builds cleaner outlines from PDF
  bookmarks and can copy your existing library: see
  [Migrating from pageindex](https://github.com/credetus/glosa/blob/main/docs/migrating-from-pageindex.md).

Python 3.10+. The API is synchronous and safe to share between threads.

## Development

```bash
uv sync
uv run pytest -q                    # offline; the corpus PDFs are optional
uv run ruff check src tests scripts
uv run python scripts/bench_memory.py
```

## License

MIT. See [LICENSE](https://github.com/credetus/glosa/blob/main/LICENSE).

glosa is derived from [PageIndex](https://github.com/VectifyAI/PageIndex)
(MIT, © 2025 Vectify AI): the flash layout engine, the tree optimizer, the
summary and standard-mode pipelines and their prompts. The full upstream notice
is in the LICENSE file.
