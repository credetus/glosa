# Flash parity goldens

Reference outputs for glosa's flash engine (`glosa.flash.extract_toc`). They
come from the reference implementation, pageindex 0.8.13
`pageindex.flash.main.extract_toc(path, workers=1, use_embedded_toc=...)`, run
read-only from a separate venv that has pageindex 0.8.13 installed (the
*reference interpreter*, given by `--ref-python` or `GLOSA_REF_PYTHON`).
Both venvs use pypdfium2 5.15.2 (PDFium 159.0.8149.0), and parity assumes that
same PDFium build.

| Path | What it is |
|---|---|
| `corpus.json` | The PDF corpus: name, URL (or `local`), sha256, pages. Written by `scripts/fetch_corpus.py`. |
| `<stem>.toc.json`, `<stem>.notoc.json` | **PATCHED** goldens (`use_embedded_toc=True` / `False`). This is glosa's parity target. |
| `stock/<stem>.toc.json`, `stock/<stem>.notoc.json` | **STOCK** reference (no patches), used to measure what dropping PyPDF2 costs. |
| `stock/summary.json` | PATCHED vs STOCK comparison, per document and flag. |
| `deviations/<stem>.toc.json` | glosa's own structure where it deliberately differs from the PATCHED golden (see "Deliberate deviations"). Written by `scripts/record_deviations.py`. |
| `.cache/golden_debug/` (gitignored, local) | Full page texts, per-page span dumps, view-box audit, diagnostics (see "Debug dumps"). |

No page text is stored here, because the corpus documents are copyrighted.
Each page is represented only by the sha256 and length of its text.

## Golden file format

Each JSON file is UTF-8, `indent=1`, `ensure_ascii=False`, with LF line endings and a trailing newline. The keys appear in this order:

| Key | Meaning |
|---|---|
| `name`, `pdf_sha256` | Corpus file and its pinned digest. Skip the comparison when your local copy differs. |
| `config` | `"patched"` or `"stock"`. |
| `reference`, `call`, `pypdfium2`, `pdfium` | Provenance. |
| `use_embedded_toc` | The flag the file was produced with (`toc` = True). |
| `page_count` | Number of pages. |
| `toc_source` | `"detected"`, `"bookmarks"` or `"hybrid"`. It is always `"detected"` for `notoc`. |
| `doc_title`, `has_abstract_or_references_section` | As returned by the reference. |
| `pages_parsed_with_pypdf2` | PATCHED: 0 (asserted while generating). STOCK: every page. |
| `structure` | Exactly as the reference returns it: nodes `{title, node_id, start_index, end_index, nodes?}`. node_ids are preorder `"0000"`, `"0001"`, and so on. `nodes` is omitted on leaves, never empty. Pages are 1-based and inclusive, and a parent covers its children. |
| `page_text_sha256` | One entry per page: `sha256(text.encode("utf-8", "surrogatepass")).hexdigest()` of the reference `page_texts[i]`. |
| `page_text_len` | One entry per page: `len(page_texts[i])`, counted in code points. |
| `page_view_boxes` | One entry per page: the `[x0, y0, x1, y1]` view box the parser used (PDF space). |

For glosa parity, compare `structure`, `toc_source`, `doc_title` and
`has_abstract_or_references_section` for equality, then compare the page-text
hashes and lengths of `page_texts`. Comparing the view boxes per page catches
view-box bugs before they surface as structure diffs.

## The PATCHED configuration (exactly what glosa replicates)

`scripts/make_golden.py` applies the patch inside the reference worker process
only. No file on disk changes. The steps are:

1. **PyPDF2 channel off.** `pageindex.flash.parser_pdfium_charlevel.pipeline._pypdf2`
   is the module-global alias through which `parse_charlevel_meta` calls
   `PyPDF2.PdfReader(path)`. It is replaced by a stand-in whose `PdfReader(...)`
   raises. `parse_charlevel_meta`'s own `try/except Exception` then leaves
   `pdf_doc = None`, which is the reference's built-in no-PyPDF2 path. As a
   result, for every page, `_page_pass1(pdf, None, ...)`:
   - never calls `_inherited_box` (the raw MediaBox and CropBox are None);
   - does not tokenize the content stream (`show_fonts = []`, `show_tzs = []`,
     `vert_names = set()`);
   - runs neither `_page_show_codes` nor `_apply_font_unicode`, so the per-char
     Unicode is PDFium's `FPDFText_GetUnicode`, unrepaired;
   - returns early from `_assign_vertical_tags` and `_assign_show_tz`, so every
     text object keeps `vertical = False` and `tz = 1.0`, and
     `_remerge_vertical` never fires.

   The same alias in `pageindex.flash.parser_pdfium_parallel` is replaced too,
   although that module goes unused with `workers=1`.
   `text_normalize._DROP_CHARS` gets one entry back: U+0002 becomes `-`
   (glosa does the same, see below). Otherwise it is unchanged: U+FFFE is
   deleted, `\t\n\r` become a space and U+00AD becomes `-`.
2. **View box from PDFium.** `pipeline._page_view_rect` is replaced by
   `view_rect_from_bbox(page, med_raw, crop_raw)`, which ignores its two box
   arguments and returns

   ```python
   B = tuple(f32_shortest(v) for v in page.get_bbox())   # or None if get_bbox() raises
   char_extract._page_view_rect(page, B, B)               # the reference's own function
   ```

   - `page.get_bbox()` is pypdfium2's `FPDF_GetPageBoundingBox`, giving
     `(left, bottom, right, top)`. That is PDFium's `CPDF_Page` box: the CropBox
     clamped to the MediaBox, **both inherited through `/Parent`**. A missing or
     empty MediaBox becomes US Letter `(0, 0, 612, 792)`, and a missing CropBox
     becomes the MediaBox.
   - `f32_shortest(v)` is the shortest decimal that rounds to the same float32
     (it tries `float(f"{v:.{d}g}")` for d = 1..9 and keeps the first whose
     float32 equals `v`). Non-finite values pass through. This recovers the
     number written in the file (`841.8900146484375` becomes `841.89`), which is
     what PyPDF2 parsed.
   - Passing B as both the MediaBox and the CropBox makes `_page_view_rect`
     return B normalized (min/max corners) whenever B has positive area. For a
     degenerate B it falls through to the reference's own non-inheriting fallback
     (`page.get_mediabox()` / `get_cropbox()`, then US Letter).
3. A counting wrapper around `pipeline._page_pass1` checks that no page saw a
   PyPDF2 document. Its result is the golden field `pages_parsed_with_pypdf2 = 0`.
4. The call is `extract_toc(path, workers=1, use_embedded_toc=flag)`. `workers=1`
   is required: spawned worker processes re-import unpatched modules. Bookmarks
   are read through pypdfium2 exactly as in stock.

Nothing else is patched.

### Why that view box (audited on all 626 corpus pages)

With PyPDF2 disabled and no view-box patch, the reference falls back to
`page.get_mediabox()` / `page.get_cropbox()`. These do not inherit
(crbug.com/pdfium/1786) and default to US Letter, so `fontspec.pdf` (A4, with the
MediaBox only on the `/Pages` node) would get `612 x 792`.
`FPDF_GetPageBoundingBox` does inherit.
`tests/test_golden_scripts.py::test_pdfium_bbox_inherits_page_boxes` pins this
behaviour on hand-built PDFs.

The **stock** box is not always the inherited box either. When the document has
no CropBox, stock `_page_view_rect` takes pypdfium2's non-inheriting
`get_cropbox()`, which falls back to the page's own MediaBox as float32 and then
to US Letter, and intersects that with the MediaBox from PyPDF2. Two effects follow:

- **A4 with an inherited MediaBox and no CropBox** (`fontspec.pdf`, all 68 pages):
  the stock view box is `(0, 0, 595.28, 792)`. The top 49.89 pt counts as off-page,
  so glyphs there are dropped.
- **No CropBox, own MediaBox** (most files): the stock box is the
  componentwise min/max of the decimal and the float32 MediaBox. Only
  `ecma404.pdf` shows it: `y1 = 842.0399780273438` where the file says `842.04`.

"Intended" below means pdf.js `Page.view` computed from PyPDF2's inherited boxes:
the CropBox clamped to the MediaBox, with a missing CropBox taken as the MediaBox.
That is what the reference aims to compute. The counts are pages where the box
equals the reference box exactly; the figure in parentheses counts pages that
match after float32 rounding.

| PDF | pages | MediaBox only inherited | PATCHED == intended | PATCHED == stock (f32) | raw `get_bbox()` == stock (f32) | reference fallback == stock (f32) |
|---|---|---|---|---|---|---|
| attention.pdf | 15 | 0 | 15 | 15 (15) | 15 (15) | 15 (15) |
| bitcoin.pdf | 9 | 0 | 9 | 9 (9) | 9 (9) | 9 (9) |
| bert.pdf | 16 | 0 | 16 | 16 (16) | 0 (16) | 0 (16) |
| gpt4.pdf | 100 | 0 | 100 | 100 (100) | 100 (100) | 100 (100) |
| darkmatter.pdf | 144 | 0 | 144 | 144 (144) | 144 (144) | 144 (144) |
| uscons.pdf | 85 | 85 | 85 | 85 (85) | 85 (85) | 85 (85) |
| ecma404.pdf | 16 | 0 | 16 | 0 (16) | 0 (16) | 0 (16) |
| etsi303645.pdf | 34 | 0 | 34 | 34 (34) | 34 (34) | 34 (34) |
| fontspec.pdf | 68 | 68 | 68 | 0 (0) | 0 (0) | 0 (0) |
| deepseek-r1.pdf | 86 | 0 | 86 | 86 (86) | 0 (86) | 0 (86) |
| deepseek-v3.pdf | 53 | 0 | 53 | 53 (53) | 0 (53) | 0 (53) |

PATCHED equals the intended box on every page, and equals the stock box
exactly on 542 of 626 pages. The 84 pages where it differs are the two stock
effects above. The diagnostic `stockbox`
(`_page_view_rect(page, B, None)`) reproduces the stock box exactly on all 626
pages, quirks included. It was not chosen because it would carry over the
y = 792 clipping. Switching is one line in `make_golden.apply_config`.

## What dropping PyPDF2 costs (PATCHED vs STOCK)

"Node diffs" align the two trees on (depth, title) and count four kinds of
difference: pages only / title / only in PATCHED / only in STOCK.

| PDF | flag | PATCHED nodes / toc_source | STOCK nodes / toc_source | identical | node diffs | pages with different text |
|---|---|---|---|---|---|---|
| attention.pdf | toc | 38 / bookmarks | 38 / bookmarks | yes | 0 / 0 / 0 / 0 | 3 of 15 |
| attention.pdf | notoc | 24 / detected | 24 / detected | yes | 0 / 0 / 0 / 0 | 3 of 15 |
| bitcoin.pdf | toc | 14 / detected | 14 / detected | yes | 0 / 0 / 0 / 0 | 1 of 9 |
| bitcoin.pdf | notoc | 14 / detected | 14 / detected | yes | 0 / 0 / 0 / 0 | 1 of 9 |
| bert.pdf | toc | 39 / detected | 39 / detected | yes | 0 / 0 / 0 / 0 | 4 of 16 |
| bert.pdf | notoc | 39 / detected | 39 / detected | yes | 0 / 0 / 0 / 0 | 4 of 16 |
| gpt4.pdf | toc | 67 / bookmarks | 67 / bookmarks | yes | 0 / 0 / 0 / 0 | 6 of 100 |
| gpt4.pdf | notoc | 62 / detected | 62 / detected | yes | 0 / 0 / 0 / 0 | 6 of 100 |
| darkmatter.pdf | toc | 73 / detected | 73 / detected | yes | 0 / 0 / 0 / 0 | 69 of 144 |
| darkmatter.pdf | notoc | 73 / detected | 73 / detected | yes | 0 / 0 / 0 / 0 | 69 of 144 |
| uscons.pdf | toc | 63 / detected | 63 / detected | yes | 0 / 0 / 0 / 0 | 0 of 85 |
| uscons.pdf | notoc | 63 / detected | 63 / detected | yes | 0 / 0 / 0 / 0 | 0 of 85 |
| ecma404.pdf | toc | 11 / detected | 11 / detected | yes | 0 / 0 / 0 / 0 | 0 of 16 |
| ecma404.pdf | notoc | 11 / detected | 11 / detected | yes | 0 / 0 / 0 / 0 | 0 of 16 |
| etsi303645.pdf | toc | 54 / bookmarks | 54 / bookmarks | yes | 0 / 0 / 0 / 0 | 0 of 34 |
| etsi303645.pdf | notoc | 41 / detected | 41 / detected | yes | 0 / 0 / 0 / 0 | 0 of 34 |
| fontspec.pdf | toc | 138 / bookmarks | 140 / bookmarks | **no** | 0 / 1 / 0 / 2 | 8 of 68 |
| fontspec.pdf | notoc | 60 / detected | 63 / detected | **no** | 2 / 1 / 0 / 3 | 8 of 68 |
| deepseek-r1.pdf | toc | 98 / bookmarks | 96 / bookmarks | **no** | 0 / 0 / 2 / 0 | 4 of 86 |
| deepseek-r1.pdf | notoc | 80 / detected | 79 / detected | **no** | 2 / 3 / 1 / 0 | 4 of 86 |
| deepseek-v3.pdf | toc | 88 / bookmarks | 88 / bookmarks | yes | 0 / 0 / 0 / 0 | 6 of 53 |
| deepseek-v3.pdf | notoc | 58 / detected | 58 / detected | yes | 0 / 0 / 0 / 0 | 6 of 53 |

Four of the 22 structures differ, and `toc_source` never does. Text differs on
101 of 626 pages. The causes:

- **Line-end hyphens (fixed).** PDFium reports many hyphens as U+0002, which
  the PyPDF2 repair turns back into `-`. Without that layer U+0002 changed
  420 of 626 pages (658 times in `uscons.pdf` alone) and defeated the
  tokenizer's hyphen rejoin (darkmatter's `Dwarf Galax\x02 ies` title). glosa
  and PATCHED therefore map U+0002 to `-`, the reference's own rule from before
  the PyPDF2 layer existed. That made darkmatter's trees identical to STOCK and
  brought the text differences down to 101 pages.
- **TeX math fonts without ToUnicode** (`darkmatter.pdf`). Symbols come out as
  control characters or ASCII: `\x12` for `(`, `Z` for `∫`, `X` for `∑`,
  `h`/`i` for `⟨`/`⟩`.
- **Math glyphs PDFium drops** (`deepseek-r1/v3.pdf`, italic `𝑟 𝑜 𝐴 ...`). The
  repair layer re-synthesizes them. Without it, `deepseek-r1` picks up a
  display formula as a heading and gains `3.1. Model-based Rewards` (toc), and
  the notoc tree regroups section 3.
- **gpt4.pdf**: the rotated chart labels of Figure 4 come apart and change
  order, giving `Mac oeconomics`, `Gove\nr\nS emifinal` and `o g y`. STOCK
  reads them whole. This is the content-stream channel at work (Tz scale and
  per-object tagging).
- **fontspec.pdf**: its structure diffs come from the **view box, not from
  PyPDF2**. With the stock-emulating box (`stockbox`) its trees are identical to
  STOCK. PATCHED keeps the top 50 pt of each page, which STOCK clips.

Structures that differ because of PyPDF2 alone: 2 of 22 (deepseek-r1 ×2).
fontspec's 2 come from the view box.

The diagnostic `hyphen` (PATCHED plus `_DROP_CHARS[0x02] = "-"`) is now
identical to PATCHED, because PATCHED includes that entry.

## Determinism

- Two full runs (`--diagnostic`, 6 jobs) produced byte-identical goldens and
  byte-identical debug dumps (page texts, span dumps, view boxes, diagnostics).
  `--check` regenerates into a temp dir and byte-compares.
- STOCK `workers=1` against the default worker count gives identical output
  (structure, toc_source, doc_title, flags, every page text) on
  `deepseek-r1.pdf` (86 pages), `gpt4.pdf` (100) and `darkmatter.pdf` (144). For
  those runs the reference really used its 16-process spawn pool: no page was
  parsed in the parent. Below 64 pages the default path on Windows is
  sequential anyway. PATCHED can only run with `workers=1`.

## Deliberate deviations (`deviations/`)

glosa's flash outlines differ from the reference on purpose in one place:
how detected headings are matched to bookmarks. The reference anchors each
detected heading to the **last** bookmark that starts on or before its page,
and checks for a duplicate against that bookmark only. That fails in two
common cases, and the heading is filed under the wrong bookmark as a
duplicate:

- **Several sections start on one page**, as in most papers. In "Attention
  Is All You Need", "1 Introduction" ends up under "Model Architecture" and
  "5 Training" under "Regularization".
- **A bookmark targets the page before its numbered heading.** On the next
  page the reference accepts only the exact title, so in the DeepSeek-V3
  report "5.4. Discussion" ends up under "Self-Rewarding".

glosa compares the heading with every bookmark that starts on its page or
the page before and picks the one it repeats
(`glosa.flash.embedded_toc._matching_anchor`). On the page before, the
bookmark's title behind a section number ("5.4.", "B.") also counts as the
same heading (`_numbered`). When nothing matches, the reference's choice
stands.

The reference goldens above stay exactly what pageindex returns. For each
bookmarked document whose structure differs,
`deviations/<stem>.toc.json` holds glosa's expected structure as
`{name, pdf_sha256, use_embedded_toc, reason, structure}`. Only the
structure deviates. `test_flash_golden.py` still requires the page texts,
view boxes, `doc_title`, `toc_source` and abstract flag to equal the
reference, and requires each deviation to really differ from it.
`test_golden_data.py` checks that deviations exist only for `toc` goldens
whose `toc_source` is `bookmarks` or `hybrid`.

| PDF | Reference nodes | glosa nodes |
|---|---|---|
| attention.pdf | 38 | 24 |
| etsi303645.pdf | 54 | 43 |
| fontspec.pdf | 138 | 106 |
| gpt4.pdf | 67 | 54 |
| deepseek-r1.pdf | 98 | 70 |
| deepseek-v3.pdf | 88 | 63 |

The two deepseek deviations are checked only where those `local` PDFs are
available (see `GLOSA_CORPUS_DIRS` below).

```
uv run python scripts/record_deviations.py                        # every corpus PDF present
uv run python scripts/record_deviations.py --only deepseek-r1.pdf  # one PDF (repeatable)
```

`record_deviations.py` runs glosa, not the reference. It writes a
deviation only when everything but the structure still equals the
reference golden, and it removes a deviation whose document matches again.

## Regenerating

Both scripts write only inside this project: `.cache/` and `tests/golden/`.
The reference venv and the uv cache are used read-only, through the
interpreter's `-I -B` flags and `sys.dont_write_bytecode`.

```
# 1. corpus (stdlib downloader: 60 s socket timeout, 60 MiB cap, %PDF- check, pinned sha256)
uv run python scripts/fetch_corpus.py              # or --offline to verify only

# 2. goldens: run from a directory OUTSIDE the project with no .env above it
cd <scratch dir>
<ref python> -I -B <glosa>/scripts/make_golden.py --cwd .
#   --diagnostic          also run nopypdf2 / stockbox / hyphen into .cache/golden_debug
#   --check               regenerate into a temp dir and byte-compare (exit 1 on drift)
#   --workers-check gpt4.pdf   STOCK workers=1 vs default workers
#   --only NAME           limit to one PDF (repeatable)
# or from the glosa venv: uv run python scripts/make_golden.py --ref-python <ref python> --cwd <dir>
```

Two environment variables point the scripts and the tests at files outside
the project, so no local path is ever committed:

- `GLOSA_REF_PYTHON`: the reference interpreter. `--ref-python` overrides it.
  When neither is given, `make_golden.py` uses the interpreter running it if
  that one has pageindex installed. The byte-for-byte reference test is
  skipped without it.
- `GLOSA_CORPUS_DIRS`: extra folders (os.pathsep-separated) searched by name
  for corpus PDFs after `.cache/corpus/`. This is how the two `local`
  documents are found.

Each reference run is a separate `python -I -B make_golden.py --worker ...`
process, and each one is guarded:

- **No `.env` loading.** The worker registers a bare stand-in module for the
  top-level `pageindex` package, so only `pageindex.flash.*` (and
  `pageindex.naming`) execute. `pageindex/__init__.py` and `pageindex.utils`,
  whose import-time `load_dotenv(find_dotenv(usecwd=True))` would walk up from
  the working directory, never run. The worker asserts that `dotenv`,
  `pageindex.utils`, `pageindex.client` and `litellm` were not imported.
- **Working directory.** The working directory must be outside the project.
  The orchestrator refuses one that has a `.env` in it or above it; it only
  checks that the file exists and never opens it.
- **Environment.** The worker's environment is reduced to an allowlist of
  OS variables, so `OPENAI_*` and other secrets are dropped.

## Debug dumps (`.cache/golden_debug/`, local only)

- `patched/`, `stock/` (and, with `--diagnostic`, `nopypdf2/`, `stockbox/`,
  `hyphen/`):
  - `<stem>.<toc|notoc>.page_texts.json`: the full page texts.
  - `<stem>.spans.jsonl`: one line per page, `{"page", "view_box", "rotation", "spans": [[text, x0, y0, x1, y1, font_size, font_name], ...]}`.
    The spans are `parse_charlevel_meta` output in paint order, in PDF space
    with y up: (x0, y0) is the left edge and the baseline, (x1, y1) the right
    edge and the baseline + fs. Coordinates are rounded to 3 decimals and the
    font size to 4. `font_name` is the subset-stripped, normalized `Span.font_name`.
  - Diagnostic configurations also get golden-format `<stem>.<flag>.json` files.
- `viewbox/<stem>.json`: per page, the inherited and own boxes plus the `stock`,
  `intended`, `fallback`, `bbox_raw`, `patched` and `stockbox` candidates.
  `viewbox_summary.json` aggregates them.
- `diagnostic_summary.json`: each diagnostic configuration compared with both
  STOCK and PATCHED.
- `workers_check.<stem>.json`: the result of each `--workers-check` run.

## Corpus

The downloads are pinned by sha256 in `scripts/fetch_corpus.py`. The two
`local` files are not downloaded: put copies with the pinned sha256 in
`.cache/corpus/`, or list the folder that holds them in `GLOSA_CORPUS_DIRS`.
They are used in place and never copied. Tests that need a missing PDF are
skipped.

| name | source | pages | bookmarks | page size | MediaBox inherited | why it is here |
|---|---|---|---|---|---|---|
| attention.pdf | arXiv 1706.03762v7 | 15 | 22 | US Letter | no | single column, bookmarks |
| bitcoin.pdf | bitcoin.org/bitcoin.pdf | 9 | 0 | US Letter | no | short, no TOC at all |
| bert.pdf | arXiv 1810.04805v2 | 16 | 0 | A4 (595.276 x 841.89) | no | two-column, A4 |
| gpt4.pdf | arXiv 2303.08774v6 | 100 | 26 | US Letter | no | long report with bookmarks |
| darkmatter.pdf | arXiv hep-ph/0404175v2 | 144 | 0 | US Letter | no | printed TOC, no bookmarks, TeX math fonts |
| uscons.pdf | govinfo.gov CDOC-110hdoc50 (US Constitution, GPO) | 85 | 0 | US Letter | **yes** | printed TOC, no bookmarks, inherited box |
| ecma404.pdf | ecma-international.org ECMA-404 2nd ed. | 16 | 0 | A4 (595.32 x 842.04 / 841.92) | no | A4, printed TOC, no bookmarks |
| etsi303645.pdf | etsi.org EN 303 645 V2.1.1 | 34 | 33 | A4 (595 x 842) | no | A4, printed TOC and bookmarks, per-page CropBox |
| fontspec.pdf | TeX Live 2024 frozen archive, `fontspec.doc.tar.xz` member `doc/latex/fontspec/fontspec.pdf` | 68 | 96 | A4 (595.28 x 841.89) | **yes** | XeLaTeX: A4 with the MediaBox only on `/Pages` |
| deepseek-r1.pdf | local copy (not downloaded) | 86 | 61 | A4 | no | the cookbook document |
| deepseek-v3.pdf | local copy (not downloaded) | 53 | 53 | A4 | no | the cookbook document, printed TOC |

Not used: EUR-Lex PDFs (their URL returns an HTML bot challenge), and RFC
`pdfrfc/*.txt.pdf` (no longer served). `rfc-editor.org/rfc/rfc9110.pdf`
works, but it has bookmarks and is 194 pages, so it was left out to keep the
run short.
