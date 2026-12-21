# Document Processing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Project overrides (CLAUDE.md wins over the skills):** make **no commits** while developing. There are no per-task commit steps. Load the `clean-code` skill before writing production code (`src/`). No per-task review: when all tasks are done, run `/clean-code:review <changed files> --fix` until the verdict is `approve`, then `make check`, then present for the author's review. Commits, push and PR happen only after approval (see "After approval").

**Goal:** A new `doctrace_engine` package turns PDF bytes into clean, page-attributed, token-sized chunks through three traced stages (parse → normalize → chunk), running fully offline on models fetched once by `make models`.

**Architecture:** `doctrace_engine` follows the foundation layout: `ports` (the `PdfConverter` Protocol), `documents` (hand-over models and errors), `stages/{parsing,normalization,chunking}` (one callable class each, one span each), `adapters/docling` (the only home of `docling`, `transformers`, `huggingface_hub`). `DoclingDocument` (docling-core) is the document model passed between stages; `HybridChunker` sizes chunks with the Qwen3-Embedding tokenizer.

**Tech Stack (verified 2026-12-21: locked, installed and run on CPython 3.14.10 in a throwaway project, see the spec's "Verified" note):** `docling==2.159.1` (now a meta-package over `docling-slim[standard]`) · `docling-core[chunking]==2.110.0` · `transformers==5.27.1` (imported directly by the tokenizer adapter, so pinned directly) · `huggingface-hub==2.8.0` · `torch==2.16.0` / `torchvision==0.29.2` from `https://download.pytorch.org/whl/cpu` · dev: `reportlab==5.1.3`. Tokenizer: `Qwen/Qwen3-Embedding-0.6B` at revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` (files `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`). Context7 lookups done: `PdfPipelineOptions(artifacts_path=...)`, `AcceleratorOptions(device, num_threads)`, `download_models(output_dir, with_layout, with_tableformer, ...)`, `ConversionStatus` / `ErrorItem.page_no`, `HybridChunker(tokenizer=HuggingFaceTokenizer(...))`, `contextualize`, `chunk.meta.doc_items[*].prov[*].page_no`, `chunk.meta.headings`, `ContentLayer.FURNITURE`.

**Spec:** [`docs/superpowers/specs/2026-12-21-document-processing-design.md`](../specs/2026-12-21-document-processing-design.md)

## Global Constraints

- Dependencies pinned exactly (`==`) with `uv add --package doctrace-engine`; dev deps with `uv add --dev`; never hand-edit `uv.lock`.
- `docling`, `transformers`, `huggingface_hub` are imported only under `doctrace_engine.adapters.docling`. Stages may import `docling_core`.
- Stages never import each other; shared hand-over types live in `doctrace_engine.documents`.
- Each stage takes a `opentelemetry.trace.Tracer` in its constructor (the codebase injects tracers, see `doctrace_api.readiness`) and opens exactly one span: `ingestion.parse`, `ingestion.normalize`, `ingestion.chunk`.
- Span attribute names exactly as the spec lists them (`doctrace.page_count`, …).
- `NoTextLayerError` message exactly: `no text layer (scanned PDFs are not supported)`.
- Error messages, logs and span attributes never contain document text.
- No network after `make models`: tokenizer loaded with `local_files_only=True`, Docling with `artifacts_path`.
- New variables (exact defaults): `DOCTRACE_MODELS_DIR=models`, `DOCTRACE_TOKENIZER_REPO=Qwen/Qwen3-Embedding-0.6B`, `DOCTRACE_TOKENIZER_REVISION=97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, `DOCTRACE_CHUNK_MAX_TOKENS=512`, `DOCTRACE_PARSE_TIMEOUT_SECONDS=300`, `DOCTRACE_PARSE_THREADS=4`. `.env` stays key-for-key with `.env.example`.
- Logging only through structlog; one completion event per stage.

## Review Focus

1. **A PDF whose pages are all furniture-like** (a slide deck where every page holds only the same top-band title): normalization moves every body item, after parsing has already passed the text check. Expected: chunking returns zero chunks without crashing (task 6 decides the status for a zero-chunk document). Test in Task 4 (`test_document_with_only_furniture_yields_no_chunks`).
2. **Normalization of text that NFKC changes in length** (`ﬁ` → `fi`): only `text` changes; `orig` and provenance `charspan` stay as Docling produced them. Test in Task 3 (`test_orig_and_provenance_untouched`).
3. **A heading path longer than `max_tokens`**: must not raise; the chunk is kept and counted. Test in Task 4 (`test_overflowing_heading_path_is_kept_and_counted`).
4. **Docling timeout surfacing as `PARTIAL_SUCCESS`** (verified: it does, with `FailureCategory.TIMEOUT` error items): must raise `PdfConversionError`, not index an empty or half document. Test in Task 5 (`test_timeout_fails_the_document`, with `parse_timeout_seconds=0.001`).
5. **Models missing** (fresh clone, no `make models`): constructing the converter or tokenizer fails with a message naming `make models`, not a Hugging Face network error. Test in Task 5 (`test_missing_models_name_make_models`).

---

### Task 1: Engine package, settings, workspace wiring

**Files:**
- Create: `packages/engine/pyproject.toml` (same shape as `packages/core/pyproject.toml`; description "doctrace RAG pipeline: stages, ports and adapters."), `packages/engine/src/doctrace_engine/__init__.py`, `packages/engine/src/doctrace_engine/settings.py`
- Modify: root `pyproject.toml` (torch CPU index + sources, isort `known-first-party`, coverage `source`, importlinter `root_packages`, contract 3, pytest marker `models` and addopts), `packages/api/Dockerfile` and `packages/ui/Dockerfile` (add `COPY packages/engine/pyproject.toml packages/engine/`), `.env.example`, `.env`, `.gitignore`, `.dockerignore`
- Test: `packages/engine/tests/test_settings.py`

**Interfaces:**
- Produces: `class EngineSettings(CoreSettings)` with `models_dir: Path = Path("models")`, `tokenizer_repo: str`, `tokenizer_revision: str`, `chunk_max_tokens: PositiveInt = 512`, `parse_timeout_seconds: PositiveFloat = 300`, `parse_threads: PositiveInt = 4`; properties `docling_models_dir -> Path` (`models_dir / "docling"`) and `tokenizer_dir -> Path` (`models_dir / "tokenizer"`).

- [ ] **Step 1: Write the failing tests.**
  - `test_defaults`: `EngineSettings(_env_file=None)` has every default from Global Constraints, and `docling_models_dir == Path("models/docling")`, `tokenizer_dir == Path("models/tokenizer")`.
  - `test_every_setting_is_documented`: for every field of `EngineSettings`, `.env.example` (found from the repo root relative to the test file) contains a line starting `DOCTRACE_<FIELD_UPPER>=`.
  - `test_rejects_non_positive_chunk_size`: `chunk_max_tokens=0` → `ValidationError`.
- [ ] **Step 2: Run** `uv run pytest packages/engine -v` → FAIL (no package).
- [ ] **Step 3: Wire the workspace.** Root `pyproject.toml`:
  ```toml
  [[tool.uv.index]]
  name = "pytorch-cpu"
  url = "https://download.pytorch.org/whl/cpu"
  explicit = true

  [tool.uv.sources]
  torch = { index = "pytorch-cpu" }       # GPU is reserved for Ollama (STACK "VRAM budget")
  torchvision = { index = "pytorch-cpu" }
  ```
  Then `uv add --package doctrace-engine docling==2.159.1 "docling-core[chunking]==2.110.0" transformers==5.27.1 huggingface-hub==2.8.0 torch==2.16.0 torchvision==0.29.2` and the workspace dep on `doctrace-core`; `uv add --dev reportlab==5.1.3`. `torch`/`torchvision` must be direct dependencies: uv applies `[tool.uv.sources]` only to direct ones (verified: without them the lock pulls 15 `nvidia-*` packages). In `packages/engine/pyproject.toml`, put a one-line comment above them saying so. Check `uv.lock` resolves `torch` `2.16.0+cpu` and `grep -c '^name = "nvidia' uv.lock` → 0.
  Pytest: marker `models: needs model artifacts from make models`; addopts `-m "not integration and not models"`. Contract 3 (`forbidden`, source `doctrace_engine`, forbidden `doctrace_api`, `doctrace_ui`).
  `.gitignore`: `models/`. `.dockerignore` needs nothing: it is an allow-list, so `models/` is already excluded.
- [ ] **Step 4: Implement** `settings.py` and the six variables in `.env.example` (a comment above each; the tokenizer repo comment says it must be the tokenizer of `DOCTRACE_EMBEDDING_MODEL`, and the `DOCTRACE_EMBEDDING_MODEL` comment gets the mirror sentence) and `.env`.
- [ ] **Step 5: Run** `uv run pytest packages/engine -v` → PASS; `make imports` → all contracts kept; `docker compose build api ui` → builds.

### Task 2: Hand-over models, converter port, parsing stage

**Files:**
- Create: `src/doctrace_engine/documents.py`, `src/doctrace_engine/ports/__init__.py`, `ports/pdf_converter.py`, `stages/__init__.py`, `stages/parsing/{__init__,models,stage}.py`
- Test: `packages/engine/tests/conftest.py`, `packages/engine/tests/stages/test_parsing.py`

(Paths under `packages/engine/` from here on.)

**Interfaces:**
- Produces:
  - `documents.py`: `class DocumentProcessingError(Exception)`; `class NoTextLayerError(DocumentProcessingError)`; `class PdfConversionError(DocumentProcessingError)`; `class ChunkWithoutPageError(DocumentProcessingError)`; `class ParsedDocument(BaseModel)` (`document: DoclingDocument`, `page_count: int`, `failed_pages: list[int]`, `pages_without_text: list[int]`, `text_item_count: int`, `text_char_count: int`); `class NormalizedDocument(BaseModel)` (`document`, `page_count`, `failed_pages`, `pages_without_text`, `report: NormalizationReport`), with `NormalizationReport` and `MovedFurniture` (`text: str`, `pages: list[int]`, `reason: Literal["repeating", "page_number"]`) defined here too because `NormalizedDocument` carries them. All models `frozen=True`.
  - `ports/pdf_converter.py`: `class PdfConversion(BaseModel)` (`document: DoclingDocument`, `page_count: int`, `failed_pages: list[int]`); `class PdfConverter(Protocol): def convert(self, pdf: bytes, filename: str) -> PdfConversion`.
  - `stages/parsing/models.py`: `class ParseInput(BaseModel)` (`pdf: bytes`, `filename: str`).
  - `stages/parsing/stage.py`: `class ParsingStage` — `__init__(self, converter: PdfConverter, tracer: Tracer)`, `__call__(self, request: ParseInput) -> ParsedDocument`.
  - `tests/conftest.py` fixtures: `span_exporter` (an `InMemorySpanExporter` behind a `TracerProvider`) and `tracer` (from that provider); `build_document` — a factory `(pages: list[list[TextSpec]], page_height=800.0) -> DoclingDocument` where `TextSpec` is a small dataclass (`text`, `label=DocItemLabel.TEXT`, `band: Literal["top", "body", "bottom"] = "body"`, `level` for headings) placing each item's bbox in the top 5 %, middle, or bottom 5 % of the page (bottom-left origin, as Docling's PDF backend produces).
- Counting rule: body items only (`document.iterate_items()` default layers); `text_char_count` sums `len(item.text.strip())`; `pages_without_text` = pages `1..page_count` not in `failed_pages` with no body text item.

- [ ] **Step 1: Write the failing tests** (fake converter class in the test file returns a canned `PdfConversion`):
  - `test_document_without_text_raises`: empty document → `NoTextLayerError`, `str(error) == "no text layer (scanned PDFs are not supported)"`.
  - `test_counts_and_failed_pages_carried`: 3 pages, page 2 failed → `failed_pages == [2]`, `text_item_count`, `text_char_count` match the built document.
  - `test_text_less_page_of_mixed_document_listed`: pages 1 and 3 with text, page 2 empty, none failed → `pages_without_text == [2]`.
  - `test_furniture_does_not_count_as_text`: only a `PAGE_HEADER` item → `NoTextLayerError`.
  - `test_emits_one_parse_span`: exactly one finished span named `ingestion.parse` with `doctrace.page_count`, `doctrace.failed_page_count`, `doctrace.pages_without_text_count`, `doctrace.text_item_count`.
- [ ] **Step 2: Run** `uv run pytest packages/engine/tests/stages/test_parsing.py -v` → FAIL.
- [ ] **Step 3: Implement** the files above; the stage logs `document_parsed` (counts only, plus `filename`) and a warning `pages_without_text` when that list is non-empty.
- [ ] **Step 4: Run** the same → PASS.

### Task 3: Normalization stage

**Files:**
- Create: `stages/normalization/{__init__,stage,text,furniture}.py` (`text.py`: pure string rules; `furniture.py`: band and repetition detection; `stage.py`: composition + span)
- Test: `tests/stages/normalization/test_text.py`, `test_furniture.py`, `test_stage.py`

**Interfaces:**
- Consumes: `ParsedDocument`, `NormalizedDocument`, `NormalizationReport`, `MovedFurniture` (Task 2), `build_document` fixture.
- Produces: `class NormalizationStage` — `__init__(self, tracer: Tracer)`, `__call__(self, parsed: ParsedDocument) -> NormalizedDocument`. `text.py`: `def clean_text(text: str) -> str` (soft hyphens, NFKC, whitespace; de-hyphenation is Docling's, see spec). Constants in `furniture.py`: `PAGE_BAND_FRACTION = 0.10`, `MIN_REPEAT_PAGE_SHARE = 0.5`, `MIN_REPEAT_PAGES = 3`.
- Rules exactly as the spec's "Normalization" section. Repetition key: cleaned text, lower-cased, each run of digits replaced by `#`. Band test uses the bbox converted to top-left origin (`bbox.to_top_left_origin(page_height)`). Page-number pattern (case-insensitive, whole text): `(page\s+)?(\d+|[ivxlcdm]+)(\s*(/|of)\s*\d+)?`. Moving = setting `item.content_layer = ContentLayer.FURNITURE` on the deep copy. Table cells get rules 1 and 3 only.

- [ ] **Step 1: Write the failing tests.**
  - `test_text.py`: `clean_text("eﬃcient­ly")` → `"efficiently"`; `"well-known"` unchanged (real hyphens survive); `"a \n\t b  "` → `"a b"`; full-width `"ＡＢＣ"` → `"ABC"`; a clean string is returned unchanged.
  - `test_furniture.py`: header `"ACME Report"` in the top band on 3 of 3 pages → moved, reason `repeating`, pages `[1, 2, 3]`; `"Page 2 of 3"`, `"7"`, `"xii"`, `"3 / 40"` in the bottom band → moved, reason `page_number`; the same line in the body band on every page → not moved; a top-band line on 2 of 2 pages → not moved (`MIN_REPEAT_PAGES`); a top-band line on 3 of 8 text pages → not moved; share measured against pages with text (3 of 4 text pages with 2 text-less pages → moved).
  - `test_stage.py`: `test_orig_and_provenance_untouched` (Review Focus 2); `test_input_not_mutated` (the input `ParsedDocument.document` dumps identically before and after); `test_report_counts` (`changed_item_count`, `furniture`); `test_emits_one_normalize_span` with `doctrace.changed_item_count` and `doctrace.moved_furniture_count`.
- [ ] **Step 2: Run** `uv run pytest packages/engine/tests/stages/normalization -v` → FAIL.
- [ ] **Step 3: Implement.** The stage logs `document_normalized` with the counts.
- [ ] **Step 4: Run** the same → PASS.

### Task 4: Chunking stage

**Files:**
- Create: `stages/chunking/{__init__,models,stage}.py`
- Test: `tests/stages/test_chunking.py` (plus a `FakeTokenizer` in `tests/conftest.py`)

**Interfaces:**
- Consumes: `NormalizedDocument`, `ChunkWithoutPageError` (Task 2), `build_document` fixture.
- Produces:
  - `models.py`: `class ChunkInput(BaseModel)` (`document_id: UUID`, `filename: str`, `normalized: NormalizedDocument`); `class Chunk(BaseModel)` (`document_id`, `filename`, `chunk_index: int`, `text: str`, `embedding_text: str`, `section_path: list[str]`, `page_start: int`, `page_end: int`, `token_count: int`, `content_hash: str`); `class ChunkedDocument(BaseModel)` (`chunks: list[Chunk]`, `max_tokens: int`, `oversized_chunk_count: int`). Frozen.
  - `stage.py`: `class ChunkingStage` — `__init__(self, tokenizer: BaseTokenizer, tracer: Tracer)` (docling-core's `BaseTokenizer`; its `get_max_tokens()` is the limit), `__call__(self, chunk_input: ChunkInput) -> ChunkedDocument`.
  - `tests/conftest.py`: `FakeTokenizer(BaseTokenizer)` counting whitespace-separated words, `max_tokens` configurable. First check (context7 / docling-core source) which `BaseTokenizer` methods `HybridChunker` calls (`count_tokens`, `get_max_tokens`, `get_tokenizer` for semchunk); implement exactly those.
- `content_hash = hashlib.sha256(embedding_text.encode()).hexdigest()`. `chunk_index` assigned after empty chunks are dropped, so it stays contiguous from 0.

- [ ] **Step 1: Write the failing tests** (FakeTokenizer with `max_tokens=20` unless stated):
  - `test_chunk_pages_span_its_items`: a paragraph on page 1 merged with one on page 2 under the same heading → `page_start == 1`, `page_end == 2`.
  - `test_section_path_from_headings`: H1 "Intro" › H2 "Scope" › paragraph → `section_path == ["Intro", "Scope"]`, `embedding_text` starts with `"Intro"` and contains the paragraph, `text` does not contain `"Intro"`.
  - `test_indexes_contiguous_and_metadata_carried`: a document with a whitespace-only body item between two paragraphs under different headings → no chunk has empty `text`, indexes are `[0, 1, …]` with no gap, every chunk has the input `document_id` and `filename`.
  - `test_long_paragraph_split_within_limit`: 100-word paragraph → several chunks, each `token_count <= 20`, `oversized_chunk_count == 0`.
  - `test_overflowing_heading_path_is_kept_and_counted` (Review Focus 3): a 25-word heading → no exception, `oversized_chunk_count >= 1`, the over-limit chunk is present.
  - `test_furniture_never_in_chunks`: an item moved to `FURNITURE` → its text in no chunk.
  - `test_hash_depends_on_embedding_text_only`: same document chunked under two `document_id`s → identical hashes; changing one word changes exactly that chunk's hash.
  - `test_missing_provenance_raises`: a body item with `prov=[]` → `ChunkWithoutPageError`.
  - `test_document_with_only_furniture_yields_no_chunks` (Review Focus 1): `chunks == []`, no exception.
  - `test_emits_one_chunk_span` with `doctrace.chunk_count`, `doctrace.max_chunk_tokens`, `doctrace.mean_chunk_tokens`, `doctrace.oversized_chunk_count` (mean 0 when no chunks).
- [ ] **Step 2: Run** `uv run pytest packages/engine/tests/stages/test_chunking.py -v` → FAIL.
- [ ] **Step 3: Implement.** `HybridChunker(tokenizer=tokenizer, merge_peers=True)`; pages from `prov.page_no` over `chunk.meta.doc_items`; `section_path = chunk.meta.headings or []`. Logs `document_chunked` and one `oversized_chunk` warning per chunk over the limit (index and token count only).
- [ ] **Step 4: Run** the same → PASS.

### Task 5: Docling adapter, model download, fixtures, contracts

**Files:**
- Create: `adapters/__init__.py`, `adapters/docling/{__init__,converter,tokenizer,download}.py`, `tests/fixtures/make_fixtures.py`, `tests/fixtures/text.pdf`, `tests/fixtures/scanned.pdf`
- Modify: `Makefile` (`models` target; `test-integration` runs `-m "integration or models"` and its help says it needs `make up` and `make models`), root `pyproject.toml` (contracts 4, 5, 6; coverage `omit` adds `*/adapters/docling/*` with the comment `# Needs downloaded models; covered by the models-marked tests.`)
- Test: `tests/adapters/test_docling_models.py` (all `@pytest.mark.models`), `tests/adapters/test_missing_models.py` (unit)

**Interfaces:**
- Consumes: `PdfConverter`, `PdfConversion`, `PdfConversionError` (Task 2), `EngineSettings` (Task 1), all three stages.
- Produces:
  - `converter.py`: `class DoclingPdfConverter` (implements `PdfConverter`) — `__init__(self, settings: EngineSettings)` builds the `DocumentConverter` once with the spec's pipeline options; raises `FileNotFoundError` naming `make models` when `settings.docling_models_dir` is missing.
  - `tokenizer.py`: `def load_embedding_tokenizer(settings: EngineSettings) -> BaseTokenizer` — `HuggingFaceTokenizer(tokenizer=AutoTokenizer.from_pretrained(settings.tokenizer_dir, local_files_only=True), max_tokens=settings.chunk_max_tokens)`; same `make models` error when the directory is missing.
  - `download.py`: `def download_models(settings: EngineSettings) -> None` and a `__main__` guard that configures logging and calls it. Uses Docling's `download_models(output_dir=settings.docling_models_dir, with_layout=True, with_tableformer=True)` with every other `with_*` flag `False`, and `snapshot_download(settings.tokenizer_repo, revision=settings.tokenizer_revision, local_dir=settings.tokenizer_dir, allow_patterns=[the four tokenizer files])`.
  - Makefile: `models: ## Download Docling models and the embedding tokenizer once (needed for the models tests)` → `uv run python -m doctrace_engine.adapters.docling.download`.
  - Contracts: 4 `layers` (container `doctrace_engine`: `adapters` → `stages` → `documents` → `ports`); 5 `independence` (`doctrace_engine.stages.parsing`, `.normalization`, `.chunking`); 6 `protected` (`docling`, `transformers`, `huggingface_hub`; allowed importer `doctrace_engine.adapters.docling`).
- Timeout detection (verified against 2.159.1): a timed-out conversion comes back as `PARTIAL_SUCCESS` with an empty document and `ErrorItem`s whose `category is FailureCategory.TIMEOUT`. Raise `PdfConversionError` when any error item has that category or has `page_no is None`; otherwise `failed_pages` = sorted page numbers of the error items. Pass `raises_on_error=False` to `convert` so the status can be read.

- [ ] **Step 1: Generate fixtures.** `make_fixtures.py` (reportlab, run with `uv run python packages/engine/tests/fixtures/make_fixtures.py`) writes `text.pdf`: 3 A4 pages, running header `ACME Annual Report` at the top and `Page n of 3` at the bottom of each page, H1 `1 Introduction` and H2 `1.1 Scope` on page 1, H1 `2 Results` on page 2, a paragraph containing `docu-` at a line end and `ment` on the next line, the word `eﬃcient` with the ligature glyph, and a 3×3 table on page 3. `scanned.pdf`: one page containing only a raster image of rendered text (render with reportlab to an in-memory image, or draw text into a Pillow image if Pillow is already in the lock; no new dependency for this). Commit-ready outputs are both PDFs plus the script.
- [ ] **Step 2: Write the failing tests.**
  - `test_missing_models.py` (unit, no models): `test_missing_models_name_make_models` (Review Focus 5): settings with `models_dir=tmp_path` → both `DoclingPdfConverter(settings)` and `load_embedding_tokenizer(settings)` raise with `"make models"` in the message.
  - `test_docling_models.py` (module-level `pytestmark = pytest.mark.models`; autouse fixture sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`; converter and tokenizer are module-scoped fixtures since loading is slow):
    - `test_text_pdf_end_to_end`: parse → normalize → chunk `text.pdf` → no chunk text contains `ACME Annual Report` or `Page 1 of 3`; some chunk has `section_path` containing `"1.1 Scope"`; some chunk contains `document` and `efficient`, none contains `docu- ment`; every chunk has `1 <= page_start <= page_end <= 3`; the table's cell text appears in a chunk with `page_start == 3`; `oversized_chunk_count == 0`.
    - `test_hashes_are_deterministic`: two full runs → identical `[c.content_hash for c in chunks]`.
    - `test_scanned_pdf_has_no_text_layer`: `NoTextLayerError`.
    - `test_corrupt_bytes_fail_conversion`: `b"%PDF-1.7 not really"` → `PdfConversionError`, message without the input bytes.
    - `test_timeout_fails_the_document` (Review Focus 4): converter built with `parse_timeout_seconds=0.001` → `PdfConversionError`.
- [ ] **Step 3: Run** `uv run pytest packages/engine/tests/adapters -m "models or not models" -v` → FAIL (no adapter).
- [ ] **Step 4: Implement** the adapter, `download.py`, Makefile target, contracts and coverage omit.
- [ ] **Step 5: Run** `make models` → downloads; run it again → completes without downloading (check the log). Then `make test-integration` with the stack up → models tests PASS; `make test` → unit suite PASS with coverage ≥ 90 %; `make imports` → all contracts kept.

### Task 6: Docs and acceptance

**Files:**
- Modify: `docs/STACK.md` (Code layout: engine arrived with `ports`, `documents`, `stages`, `adapters`; Tests row: the `models` marker; Packaging row: Torch from the CPU-only index and why), `CLAUDE.md` Commands (`make models`; `make test-integration` needs `make up` and `make models`)

- [ ] **Step 1:** Update the two docs as listed.
- [ ] **Step 2: Acceptance.** `make check` → passes. `make test-integration` (stack up, models downloaded) → passes. `uv tree --package doctrace-engine | grep -i nvidia` → nothing. `git status` shows no `models/` content.
- [ ] **Step 3: Review.** Run `/clean-code:review <changed src files> --fix` until `approve`; `make check` again; present for the author's review.

## After approval

Work sits uncommitted on `task/04-document-processing` (fresh from `main`). Logical commits (each passes the commit hooks; push runs `make check`):

1. `build(engine): add engine package with settings and cpu-only torch` — Task 1 files, `uv.lock`.
2. `feat(engine): add parsing stage behind a pdf converter port` — Task 2.
3. `feat(engine): add normalization stage` — Task 3.
4. `feat(engine): add chunking stage` — Task 4.
5. `feat(engine): add docling adapter and offline model download` — Task 5 (fixtures included).
6. `docs: add document processing spec and plan, update stack and commands` — this plan, the spec, Task 6 docs.

Push, open the PR (ready to merge, not draft), report the link. Never merge until told to.
