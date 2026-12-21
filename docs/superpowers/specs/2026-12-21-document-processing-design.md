# Task 4 — Document processing: design

Date: 2026-12-21 · Parent design: [`docs/DESIGN.md`](../../DESIGN.md) · Stack: [`docs/STACK.md`](../../STACK.md)
· Previous task: [app database](2026-12-21-app-database-design.md)

## Intent

Turn the bytes of a text-based PDF into clean, structure-aware chunks that know
exactly which pages and section they came from. This is the first half of
ingestion (DESIGN "Ingestion", steps 3–5): **parse → normalize → chunk**. It
creates `doctrace_engine`, the RAG pipeline package, and its first three stages.
Task 5 embeds and indexes the chunks; task 6 wires the stages to the upload
endpoint.

Pipeline visibility is the top priority, so every stage returns a typed,
serializable result that shows what it did (pages that failed, text moved out of
the body, token counts per chunk), not just the final chunks.

## Goals

1. New workspace package `packages/engine` (`doctrace_engine`) with the target
   layout from the [foundation design](2026-12-21-foundation-design.md#target-architecture-all-tasks):
   `ports/`, `stages/`, `adapters/`.
2. Three stages, each its own module with Pydantic input/output, one
   OpenTelemetry span and unit tests: **parsing**, **normalization**, **chunking**.
3. Docling runs fully offline: its layout and table models and the embedding
   model's tokenizer are downloaded once by `make models`, at pinned revisions,
   and loaded from disk afterwards.
4. Every chunk carries `document_id`, `filename`, `page_start`, `page_end`,
   `section_path`, `chunk_index`, `content_hash`, and fits the embedding model's
   token limit.
5. A PDF without a text layer fails with the DESIGN's message:
   `no text layer (scanned PDFs are not supported)`.
6. Architecture contracts 3, 4, 5 and 6 of the foundation design land with the
   modules they name.

## Non-goals (this task)

- Embedding, Qdrant, incremental re-indexing, deterministic point ids: task 5.
- Upload validation, SHA-256 dedup, background jobs, status in Postgres: task 6.
- `pipelines/ingestion.py`: arrives in task 6 with its first caller. Until then
  the stages are composed only in tests.
- A compose init service that downloads the Docling models into a volume, and
  the API image depending on the engine: task 6, when the API first runs it.
- OCR, non-PDF formats (project out of scope).

## Anti-goals

- A chunk without a page: every chunk must resolve to filename + page range, or
  citations break.
- Silent partial indexing: pages Docling could not parse are listed in the
  parsing result and logged, never dropped quietly.
- Any network call after `make models` (offline at runtime).
- Text changed beyond recognition: normalization keeps Docling's original text
  (`orig`) next to the cleaned text (`text`), so the change is inspectable.

## Package and dependencies

`packages/engine/pyproject.toml`, exact pins, looked up with context7 / PyPI at
planning time (all support Python 3.14):

| Dependency | Why |
|---|---|
| `doctrace-core` (workspace) | settings base class, tracing API |
| `docling==2.159.1` | PDF conversion (layout + table models, OCR off) |
| `docling-core[chunking]==2.110.0` | `DoclingDocument`, `HybridChunker`, `HuggingFaceTokenizer` (pulls `transformers`) |
| `transformers==5.27.1` | `AutoTokenizer`, imported directly by the tokenizer adapter |
| `huggingface-hub==2.8.0` | downloading the tokenizer once at a pinned revision |
| `torch==2.16.0`, `torchvision==0.29.2` | not imported by our code; declared only so the CPU index below applies |

**Torch on CPU only** (my call). Docling pulls `torch` and `torchvision`. The
root `pyproject.toml` adds an explicit `pytorch-cpu` index
(`https://download.pytorch.org/whl/cpu`) and routes `torch` and `torchvision` to
it through `[tool.uv.sources]`. uv applies `sources` only to **direct**
dependencies, so the engine declares both explicitly (verified: without that,
the lock still pulls the CUDA build and 15 `nvidia-*` packages; with it, none).
Why: the 8 GB GPU is reserved for Ollama (STACK "VRAM budget"), so Docling
runs on CPU anyway, and the default CUDA wheels add several GB to every
environment and image for nothing.

**Verified on 2026-12-21** in a throwaway project: this dependency set locks
and installs on CPython 3.14.10 (venv ≈ 1.5 GB); `make models`' downloads are
≈ 670 MB (Docling layout + TableFormer) and 16 MB (tokenizer); a 3-page PDF
converts offline (`HF_HUB_OFFLINE=1`) in ≈ 4–8 s on CPU with only those two
Docling models present, page headers and footers already in `FURNITURE`; the
tokenizer loads offline from its folder and drives `HybridChunker`.

Workspace wiring that must change with the new member:
`[tool.ruff.lint.isort] known-first-party`, `[tool.coverage.run] source`,
`[tool.importlinter] root_packages`, and the `COPY packages/*/pyproject.toml`
lines in the API and UI Dockerfiles (the locked sync needs every member's
manifest). The engine is not yet a dependency of `doctrace-api`.

## Module layout

```
packages/engine/src/doctrace_engine/
  settings.py                   EngineSettings(CoreSettings)
  ports/pdf_converter.py        PdfConverter Protocol, PdfConversion
  documents.py                  ParsedDocument, NormalizedDocument, error types
  stages/parsing/               models.py + stage.py
  stages/normalization/         models.py + stage.py
  stages/chunking/              models.py + stage.py
  adapters/docling/
    converter.py                DoclingPdfConverter (implements PdfConverter)
    tokenizer.py                loads the embedding tokenizer from disk
    download.py                 `python -m doctrace_engine.adapters.docling.download`
```

### Document model across stages (my call)

`DoclingDocument` (from `docling-core`, a Pydantic model) is the document
representation passed between the three stages. `HybridChunker` needs it, it
keeps page provenance (`prov.page_no`, bounding boxes) and heading structure,
and it serializes to JSON, so it is inspectable. Re-modelling it in our own
types would mean re-implementing structure-aware chunking, which the stack
explicitly hands to Docling.

The heavy part, `docling` (the converter, Torch models), stays behind the
`PdfConverter` port and is importable only by `adapters/docling`. The light data
model `docling_core` may be imported by stages.

## Stages

Each stage is a plain callable object built with its dependencies (converter,
tokenizer, settings) and called with its input model. Each opens exactly one
span (`ingestion.parse`, `ingestion.normalize`, `ingestion.chunk`) with the
attributes listed below, and logs one structlog event on completion.

### 1. Parsing

- **Input** `ParseInput`: `pdf: bytes`, `filename: str`. Bytes, not a path: the
  API receives bytes, and the stage stays free of file-system assumptions.
- **Port** `PdfConverter.convert(pdf: bytes, filename: str) -> PdfConversion`
  (`document: DoclingDocument`, `page_count: int`, `failed_pages: list[int]`).
- **Adapter** `DoclingPdfConverter`, built once and reused (model load is the
  expensive part):
  - `PdfPipelineOptions`: `do_ocr=False`, `do_table_structure=True` (Docling's
    default table mode), no picture or page images, `artifacts_path` =
    `<models_dir>/docling`, `document_timeout` from settings,
    `AcceleratorOptions(device=CPU, num_threads=<settings>)`.
  - Input as a `DocumentStream` over `BytesIO`; only `InputFormat.PDF` allowed.
  - `SUCCESS` → result. `PARTIAL_SUCCESS` → result, with the page numbers from
    the `ErrorItem`s in `failed_pages`.
  - **Timeout** (verified against 2.159.1): Docling returns `PARTIAL_SUCCESS`,
    not `FAILURE`, with an empty document and `ErrorItem`s whose `category` is
    `FailureCategory.TIMEOUT` (one per unfinished page, plus summary items
    without a page number). Any error item with that category raises
    `PdfConversionError`; so does any other `PARTIAL_SUCCESS` error item
    without a page number (the gap can't be located, so it can't be reported).
  - `FAILURE` raises `PdfConversionError` (an encrypted or corrupt PDF lands
    here). The message names the cause but never includes document content.
- **Output** `ParsedDocument`: `document`, `page_coverage: PageCoverage` (`page_count`,
  `failed_pages`, `pages_without_text`: parsed pages with no body text item, e.g.
  scanned pages of a mixed PDF; logged as a warning so a partly searchable PDF is
  never a silent gap), `text_item_count`, `text_char_count` (body layer only).
- **Rule:** `text_char_count == 0` → `NoTextLayerError("no text layer (scanned
  PDFs are not supported)")`. A PDF with some text pages and some scanned pages
  is processed; the scanned pages simply contribute no chunks (my call: OCR is
  out of scope, refusing mixed documents would refuse many real PDFs).
- **Span attributes:** `doctrace.page_count`, `doctrace.failed_page_count`,
  `doctrace.pages_without_text_count`, `doctrace.text_item_count`.

### 2. Normalization

- **Input** `ParsedDocument`. Works on a deep copy; the input is not mutated.
- **Rules**, applied to every body text item and table cell, in this order:
  1. Remove soft hyphens (U+00AD), then Unicode **NFKC** (ligatures `ﬁ` → `fi`,
     full-width forms, compatibility spaces).
  2. **Collapse whitespace** to single spaces and strip the ends.
- **De-hyphenation is Docling's job** (verified against 2.159.1): its text
  extraction already joins a word hyphenated across a line break (`docu-` /
  `ment` → `document`). Normalization does not repeat it; the end-to-end model
  test pins the behaviour so a Docling upgrade that drops it is caught.
- **Furniture**: Docling's layout model already puts page headers and footers
  in the `FURNITURE` content layer, which `HybridChunker` skips. Normalization
  catches what the layout model missed and **moves** those items to
  `FURNITURE` (never deletes them, so they stay inspectable):
  - **Repeating lines**: a text item in the top or bottom 10 % of its page
    (from its bounding box and page size) whose text, with digits masked,
    appears in that band on at least half the pages that have text (failed
    and text-less pages don't count), and on at least 3 pages.
  - **Page numbers**: a text item in the band whose whole text is a page number
    (`12`, `Page 12`, `12 / 40`, `Page 12 of 40`, roman numerals `xii`).
  - The thresholds (10 %, half, 3) are constants in the stage module, not
    settings (my call: they are algorithm details, tuned with the eval set in
    task 18 if needed).
- **Output** `NormalizedDocument`: `document`, `page_coverage` (carried over unchanged),
  plus `report: NormalizationReport` with `changed_item_count` and
  `furniture: list[MovedFurniture]` (`masked_text`, the pages it was found on, and why: `repeating` or `page_number`).
- **Span attributes:** `doctrace.changed_item_count`,
  `doctrace.moved_furniture_count`.

### 3. Chunking

- **Input** `ChunkInput`: `document_id: UUID`, `filename: str`,
  `normalized: NormalizedDocument`.
- `HybridChunker(tokenizer=..., merge_peers=True)`; the tokenizer is
  `HuggingFaceTokenizer` over the embedding model's tokenizer
  (`Qwen/Qwen3-Embedding-0.6B`, the same tokenizer Ollama's
  `qwen3-embedding:0.6b` uses) with `max_tokens` from settings.
- Per chunk:
  - `text`: the chunk's own text (what a citation shows).
  - `embedding_text`: `chunker.contextualize(chunk)`, the heading path plus the
    text (what task 5 embeds; the headings improve retrieval).
  - `section_path: list[str]`: `chunk.meta.headings` (empty when none).
  - `page_start`, `page_end`: min and max `prov.page_no` over the chunk's items.
  - `chunk_index`: 0-based position in reading order, contiguous.
  - `token_count`: tokens of `embedding_text`.
  - `content_hash`: SHA-256 hex of `embedding_text`. Content only (no index, no
    document id), so an unchanged chunk in a new version keeps its hash; task 5
    builds point ids from it.
- Chunks whose text is empty after stripping are dropped (before indexing).
- A chunk with no page provenance raises `ChunkWithoutPageError` (anti-goal:
  no chunk without a page). Docling always gives PDF items provenance, so this
  is a bug signal, not an expected path.
- Duplicate `content_hash` values inside one document are kept here; task 5
  decides how identical chunks map to points.
- **Oversized chunks are kept and reported** (my call). `HybridChunker` splits
  to `max_tokens`, but a long heading path or `contextualize()`'s joins can push
  `embedding_text` slightly over. Raising would fail a whole document over one
  chunk, and truncating or re-splitting would lose or reshuffle text. The limit
  is a retrieval-quality target, not a hard model limit (Qwen3-Embedding takes
  far longer input; task 5 sets Ollama's embedding context with headroom so
  nothing is truncated). Each such chunk is logged as a warning and counted.
- **Output** `ChunkedDocument`: `chunks: list[Chunk]`, `max_tokens`,
  `oversized_chunk_count`.
- **Span attributes:** `doctrace.chunk_count`, `doctrace.max_chunk_tokens`,
  `doctrace.mean_chunk_tokens`, `doctrace.oversized_chunk_count`.

### Errors

`NoTextLayerError`, `PdfConversionError` and `ChunkWithoutPageError` share a
base `DocumentProcessingError` in `doctrace_engine`, so task 6 can map any of
them to a `failed` status with the error's message. Messages never contain
document text.

## Settings and offline models

`EngineSettings(CoreSettings)`, all documented in `.env.example` (and mirrored
in the local `.env`):

| Variable | Default | Meaning |
|---|---|---|
| `DOCTRACE_MODELS_DIR` | `models` | where `make models` puts Docling models and the tokenizer (git- and docker-ignored) |
| `DOCTRACE_TOKENIZER_REPO` | `Qwen/Qwen3-Embedding-0.6B` | Hugging Face repo of the embedding model's tokenizer; must match `DOCTRACE_EMBEDDING_MODEL` |
| `DOCTRACE_TOKENIZER_REVISION` | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | pinned commit of that repo |
| `DOCTRACE_CHUNK_MAX_TOKENS` | `512` | token limit per chunk (`embedding_text`) |
| `DOCTRACE_PARSE_TIMEOUT_SECONDS` | `300` | Docling document timeout |
| `DOCTRACE_PARSE_THREADS` | `4` | CPU threads for Docling's models |

512 tokens (my call): a common, well-tested chunk size for RAG with ~0.6B
embedders, far below Qwen3-Embedding's context, and small enough that five
reranked chunks fit the generation prompt comfortably. Tuned in task 18.

**Download** (`make models` → `python -m doctrace_engine.adapters.docling.download`):

- Docling: `docling.utils.model_downloader.download_models(output_dir=<models_dir>/docling,
  with_layout=True, with_tableformer=True, everything else False)`. Revisions
  are pinned by the pinned Docling version.
- Tokenizer: `huggingface_hub.snapshot_download(repo, revision=<pinned>,
  allow_patterns=[tokenizer files only], local_dir=<models_dir>/tokenizer)`;
  no model weights.
- Idempotent: a second run downloads nothing. Logs through structlog.

**Loading:** the converter gets `artifacts_path`; the tokenizer is loaded with
`AutoTokenizer.from_pretrained(<local dir>, local_files_only=True)`. Neither
path can reach the network. If the files are missing, construction fails with
an error that says to run `make models`.

## Architecture contracts

Added to the root `pyproject.toml` (numbers from the foundation design):

| # | Type | Rule |
|---|---|---|
| 3 | `forbidden` | `doctrace_engine` imports neither `doctrace_api` nor `doctrace_ui` |
| 4 | `layers` | `doctrace_engine.adapters` → `stages` → `documents` → `ports` |
| 5 | `independence` | `stages.parsing`, `stages.normalization`, `stages.chunking` never import each other |
| 6 | `protected` | `docling`, `transformers`, `huggingface_hub` importable only by `doctrace_engine.adapters.docling` |

Stages hand their output to the next stage (normalization takes
`ParsedDocument`), yet contract 5 forbids stages importing each other. So the
hand-over models (`ParsedDocument`, `NormalizedDocument`, `PageCoverage`, and
`Chunk`/`ChunkedDocument` for the embedding stage) and the shared error base
live in `doctrace_engine.documents`, a layer below `stages` and above `ports`
(contract 4 becomes `adapters` → `stages` → `documents` → `ports`). Each
stage's own input model (`ParseInput`, `ChunkInput`) stays in its `models.py`. No contract uses `ignore_imports`.

## Tests

- **Unit** (no models, no services; part of `make test`):
  - Normalization on `DoclingDocument`s built in code with docling-core's API
    (pages, text items with provenance and bounding boxes): NFKC and soft
    hyphens, whitespace, repeating
    header moved to furniture, page numbers in every listed form moved, a
    repeating line in the middle of pages left alone, fewer than 3 pages left
    alone, `orig` unchanged, input not mutated.
  - Chunking with a fake word-count tokenizer (a `BaseTokenizer` subclass):
    pages span multiple pages correctly, section path, contiguous indexes,
    `token_count ≤ max_tokens` for ordinary text, a heading path long enough to
    overflow is kept and counted in `oversized_chunk_count`, furniture never
    appears in a chunk, hash
    stable for equal text and different for different text, empty chunks
    dropped, missing provenance raises.
  - Parsing with a fake `PdfConverter`: no text → `NoTextLayerError` with the
    exact message; failed pages carried through; a text-less page of a mixed
    document listed in `pages_without_text`; counts.
  - Each stage emits exactly one span with its attributes (in-memory exporter,
    as the existing tracing tests do).
  - Settings defaults and `.env.example` parity.
- **Model tests** (new marker `models`: "needs `make models`"; excluded from
  `make test`, run by `make test-integration`, whose help text changes to say
  it needs `make up` and `make models`). Run with `HF_HUB_OFFLINE=1` to prove
  no network:
  - `text.pdf` fixture end to end through the three stages with the real
    converter and tokenizer: running header and page numbers absent from all
    chunks, a heading appears in `section_path`, the hyphenated word is joined (Docling's de-hyphenation, pinned),
    page ranges match the fixture's pages, two runs give identical hashes.
  - `scanned.pdf` (image-only) → `NoTextLayerError`.
  - Corrupt bytes → `PdfConversionError`.
- **Fixtures** are tiny PDFs under `packages/engine/tests/fixtures/`, generated
  by a committed script with `reportlab` (dev dependency only; my call: a
  generator is reviewable, a binary alone is not). `text.pdf`: 3 pages, two
  heading levels, a running header and page numbers, a word hyphenated across a
  line break, a small table, an `ﬁ` ligature. `scanned.pdf`: one page that is
  only an image of text.
- **Coverage:** `adapters/docling/*` is exercised only by model tests, so it is
  omitted from the unit coverage run like the migrations are, with a comment
  saying where it is covered. The 90 % floor applies to everything else.

## Docs to update in the same PR

- `docs/STACK.md`: Code layout (engine has arrived, the `documents` module),
  the CPU-only Torch index, the `models` test marker, `make models`.
- `CLAUDE.md` Commands: `make models`; `make test-integration` needs `make up`
  and `make models`.
- `.env.example` and the local `.env`: the six new variables.
- `.gitignore`: `models/` (`.dockerignore` is an allow-list, so it is already excluded).

## Calls I made (for the author to check)

1. `DoclingDocument` is the hand-over model between preprocessing stages;
   `docling` (heavy) is adapter-only, `docling_core` (data model) is allowed in
   stages.
2. Torch from the CPU-only index everywhere.
3. Partially parsed PDFs are processed, with failed pages reported; mixed
   text/scanned PDFs are processed; only a PDF with no text at all fails.
4. Normalization moves furniture instead of deleting it; thresholds are code
   constants.
5. Chunks are 512 tokens by default, sized by the Qwen3-Embedding tokenizer;
   the hash covers the contextualized text.
6. Model download and the compose init service are split: `make models` now,
   the container wiring in task 6 with the first container that needs it.
7. A new `models` test marker instead of overloading `integration`.
8. Fixture PDFs come from a committed `reportlab` script; the generated PDFs
   are committed too, so tests never depend on regenerating them.
9. Chunks over `max_tokens` are kept, logged and counted, never truncated or
   fatal.
10. Text-less pages of mixed PDFs are listed (`pages_without_text`), like
    failed pages.
11. `DOCTRACE_TOKENIZER_REPO` and `DOCTRACE_EMBEDDING_MODEL` are kept in step
    by a comment in `.env.example` next to each, not by code (a mapping table
    would be speculative with one supported model).
