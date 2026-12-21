# Hybrid Retrieval Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Project overrides (CLAUDE.md wins over the skills):** make **no commits** while developing. There are no per-task commit steps. Load the `clean-code` skill before writing production code (`src/`). No per-task review: when all tasks are done, run `/clean-code:review <changed files> --fix` until the verdict is `approve`, then `make check`, then present for the author's review. Commits, push and PR happen only after approval (see "After approval").

**Goal:** A chat-side stage, `chat.retrieval`, embeds the transformed queries and, for each one, returns Qdrant's dense, BM25 and RRF-fused hit lists (pre-filtered by indexed version), then merges the fused lists across queries into ranked candidates.

**Architecture:** `DenseEmbedder` gains `embed_queries` (Qwen3 instruction prefix). A new `HybridSearchIndex` port (`ports/search_index.py`) is implemented by the existing `QdrantChunkIndex` with one `query_batch_points` call holding `3 × n` requests. The stage package `stages/retrieval` holds the models, a pure merge function and the stage. Chat-side failures use new `RetrievalError` / `RetrievalUnavailableError` in `engine/retrieval_errors.py`.

**Tech Stack:** existing `qdrant-client==1.20.1` (checked in the installed client: `QdrantClient.query_batch_points(collection_name, requests: Sequence[QueryRequest]) -> list[QueryResponse]`; `QueryRequest`/`Prefetch` take `query`, `using`, `filter`, `limit`, `with_payload`, `prefetch`; `TextQuery(text=str)` with `using=<text-indexed payload field>`; `RrfQuery(rrf=Rrf(k=60))`), `ollama==0.6.5`, Pydantic v2, OpenTelemetry, structlog. No new dependencies.

**Spec:** [`docs/superpowers/specs/2026-12-21-hybrid-retrieval-design.md`](../specs/2026-12-21-hybrid-retrieval-design.md)

## Global Constraints

- Exactly one span, `chat.retrieval`. Spans, log lines and error messages never contain a query, chunk text or filename.
- One `embed` call for all queries; one `query_batch_points` call for all searches.
- Every dense and BM25 search, including both prefetches of the fused request, filters on `version_id ∈ version_ids`.
- `RRF_K = 60` (constant). Settings on new `RetrievalSettings(IndexingSettings)`: `DOCTRACE_RETRIEVAL_PREFETCH_LIMIT=20`, `DOCTRACE_RETRIEVAL_CANDIDATE_LIMIT=30` (both `PositiveInt`). `.env` stays key-for-key with `.env.example`.
- Query instruction (exact): `Instruct: Given a question, retrieve passages from a document that answer it\nQuery: {query}`. Documents stay unprefixed.
- `qdrant_client` importable only by `adapters.qdrant`; `ollama` only by `adapters.ollama`.

## Review Focus

1. **A chunk outside the selected versions** (another document, or a not-yet-indexed version of the same document) must never appear in any of the three lists. Test in Task 3 (`test_search_returns_only_filtered_versions`, two versions of one document plus a second document).
2. **Expansions that repeat the same chunk**: a chunk in several queries' fused lists appears once among candidates with summed score and all query indexes. Test in Task 2 (`test_chunk_found_by_two_queries_is_merged`).
3. **Fewer hits than the limit** (tiny document): lists are shorter, nothing pads or fails, and the candidate cut takes what exists. Test in Task 2 (`test_cut_keeps_fewer_than_limit`).
4. **A query whose words are all stopwords** ("what is it?"): BM25 returns an empty list, dense still returns hits, fused equals the dense order. Test in Task 3 (`test_stopword_only_query_has_empty_bm25`).
5. **Qdrant down mid-chat**: `RetrievalUnavailableError` with no query text in its message. Test in Task 3 (`test_unreachable_qdrant_raises_unavailable`).

---

### Task 1: Errors, settings, query embedding

**Files:**
- Create: `src/doctrace/engine/retrieval_errors.py`
- Modify: `src/doctrace/engine/settings.py`, `.env.example` + `.env` (new keys after `DOCTRACE_UPSERT_BATCH_SIZE`), `src/doctrace/engine/ports/embedder.py`, `src/doctrace/engine/adapters/ollama/embedder.py`, `tests/engine/fake_embedder.py`, `pyproject.toml` (layers: `"documents | questions | retrieval_errors"`)
- Test: `tests/engine/test_settings.py`, `tests/engine/adapters/test_ollama_embedder.py`

**Interfaces:**
- Produces: `class RetrievalError(Exception)`, `class RetrievalUnavailableError(RetrievalError)`.
- Produces: `RetrievalSettings(IndexingSettings)`: `retrieval_prefetch_limit: PositiveInt = 20`, `retrieval_candidate_limit: PositiveInt = 30`.
- Produces: `DenseEmbedder.embed_queries(self, texts: Sequence[str]) -> list[DenseVector]` (docstring: raises `RetrievalUnavailableError` when unreachable, `RetrievalError` when rejected). `FakeEmbedder.embed_queries` records into `query_calls: list[list[str]]` and returns `_vector("query:" + text)`.

- [ ] **Step 1: Write failing tests**
  - `test_retrieval_defaults`: `RetrievalSettings(_env_file=None, qdrant_api_key="k")` has `20` / `30`; `0` for either raises `ValidationError`.
  - `test_embed_queries_prefixes_instruction_in_one_call`: stub client; `embed_queries(["a", "b"])` makes one `embed` call with `input == ("Instruct: Given a question, retrieve passages from a document that answer it\nQuery: a", "…Query: b")` and `truncate=False`; returns both vectors.
  - `test_embed_documents_stay_unprefixed`: existing behaviour still holds (no `Instruct:`).
  - `test_embed_queries_maps_errors` (parametrized): `ConnectionError()` / `httpx.ReadTimeout("t")` → `RetrievalUnavailableError`; `ollama.ResponseError("SECRET")` → `RetrievalError`; `"SECRET" not in str(error)`.
  - `test_embed_queries_count_mismatch_raises_retrieval_error`.
- [ ] **Step 2: Run** `uv run pytest tests/engine/test_settings.py tests/engine/adapters/test_ollama_embedder.py -q` → FAIL.
- [ ] **Step 3: Implement.** Generalise the adapter's private batch call over the error pair to raise (indexing vs retrieval), so both public methods share the count check and error mapping; queries are not batched by `embed_batch_size` (≤ 4 per question).
- [ ] **Step 4: Run** the same command → PASS.

### Task 2: Retrieval models, merge, stage

**Files:**
- Create: `src/doctrace/engine/ports/search_index.py`, `src/doctrace/engine/stages/retrieval/{__init__,models,merge,stage}.py`, `tests/engine/fake_search_index.py`
- Modify: `pyproject.toml` ("Stages are independent" gets `doctrace.engine.stages.retrieval`)
- Test: `tests/engine/stages/retrieval/test_merge.py`, `tests/engine/stages/retrieval/test_stage.py`

**Interfaces:**
- Produces in `ports/search_index.py`:
  - `SearchQuery(FrozenModel)`: `text: str`, `dense_vector: DenseVector`.
  - `RetrievedChunk(FrozenModel)`: `chunk_id: UUID`, `version_id: UUID`, `document_id: UUID`, `filename: str`, `chunk_index: int`, `text: str`, `section_path: list[str]`, `page_start: int`, `page_end: int`.
  - `ScoredHit(FrozenModel)`: `chunk_id: UUID`, `score: float`.
  - `QueryHits(FrozenModel)`: `query: str`, `dense: list[ScoredHit]`, `bm25: list[ScoredHit]`, `fused: list[ScoredHit]`, `chunks: dict[UUID, RetrievedChunk]` (every chunk the three lists reference).
  - `HybridSearchIndex(Protocol)`: `search(self, queries: Sequence[SearchQuery], version_ids: Collection[UUID], limit: int) -> list[QueryHits]` (one per query, same order; raises the retrieval errors).
- Produces in `stages/retrieval/models.py`: `RetrievalInput(FrozenModel)`: `queries: list[Question] = Field(min_length=1, max_length=4)`, `version_ids: list[UUID] = Field(min_length=1)`. `Candidate(FrozenModel)`: `chunk: RetrievedChunk`, `score: float`, `query_indexes: list[int]`. `RetrievalResult(FrozenModel)`: `query_hits: list[QueryHits]`, `candidates: list[Candidate]`, `prefetch_limit: int`, `candidate_limit: int`, `rrf_k: int`, `embedding_model: str`, `embedding_ms: float`, `search_ms: float`, `elapsed_ms: float`.
- Produces in `merge.py`: `merge_candidates(query_hits: Sequence[QueryHits], limit: int) -> list[Candidate]` — sum fused scores per `chunk_id`, record query indexes ascending, sort by score descending with a stable sort over first-seen order, cut to `limit`.
- Produces in `stage.py`: `RetrievalStage(embedder: DenseEmbedder, search_index: HybridSearchIndex, prefetch_limit: int, candidate_limit: int, tracer: Tracer)`, `__call__(RetrievalInput) -> RetrievalResult`. `RRF_K = 60` lives in `ports/search_index.py` (the adapter sends it, the stage reports it).

- [ ] **Step 1: Write failing tests**
  - merge: `test_sums_fused_scores_across_queries`, `test_chunk_found_by_two_queries_is_merged` (score = sum, `query_indexes == [0, 1]`, appears once), `test_two_query_chunk_outranks_equal_single`, `test_ties_keep_first_seen_order`, `test_cut_keeps_fewer_than_limit`, `test_cut_to_limit`, `test_no_queries_no_candidates`, `test_ignores_dense_and_bm25_lists` (only `fused` counts).
  - stage (`FakeEmbedder`, `FakeSearchIndex` that records its call and returns canned `QueryHits`): `test_embeds_all_queries_in_one_call`, `test_passes_texts_vectors_versions_and_limit`, `test_result_carries_lists_candidates_and_settings` (`rrf_k == 60`, limits, `embedding_model`), `test_span_and_log_carry_no_text` (in-memory span exporter + `structlog.testing.capture_logs`, as the query-transformation tests do; query text, filename and chunk text absent), `test_errors_propagate` (both retrieval errors), `test_input_rejects_empty_queries_and_versions`.
- [ ] **Step 2: Run** `uv run pytest tests/engine/stages/retrieval -q` → FAIL.
- [ ] **Step 3: Implement** ports, models, merge, stage. Span attributes: `doctrace.retrieval_query_count`, `…_version_count`, `…_dense_hit_count`, `…_bm25_hit_count`, `…_fused_hit_count` (totals), `…_candidate_count`, `…_prefetch_limit`, `…_candidate_limit`, `…_rrf_k`, `…_embedding_ms`, `…_search_ms`, `…_ms`, `doctrace.embedding_model`. Log event `chunks_retrieved` with the same counts. Use `timed` from `doctrace.core.timing`.
- [ ] **Step 4: Run** → PASS; `make imports` passes.

### Task 3: Qdrant hybrid search

**Files:**
- Modify: `src/doctrace/engine/adapters/qdrant/index.py`, `pyproject.toml` (Qdrant guidance: "Reach it through the VectorIndex or HybridSearchIndex port.")
- Test: `tests/engine/adapters/test_qdrant_search.py` (integration, reuses the per-test collection fixtures from `test_qdrant_index.py`; move them into `tests/engine/adapters/conftest.py` rather than copying)

**Interfaces:**
- Consumes: `HybridSearchIndex`, `SearchQuery`, `QueryHits`, `RetrievedChunk`, `ScoredHit`, `RRF_K`, the retrieval errors.
- Produces: `QdrantChunkIndex.search(...)` per the port. `_call_qdrant` gains the error pair to raise, so indexing keeps `ServiceUnavailableError`/`IndexingError` and search raises `RetrievalUnavailableError`/`RetrievalError`.

- [ ] **Step 1: Write failing integration tests** (index with `IndexingStage` + `FakeEmbedder(dimensions=1024)`; search vectors from `FakeEmbedder._vector` of a chunk's `embedding_text` so dense finds that chunk first):
  - `test_search_returns_only_filtered_versions`: document A v1 and v2, document B v1; filter `[A.v2]` → every hit in dense, bm25 and fused has `version_id == A.v2`.
  - `test_returns_one_triple_per_query_in_order`: two queries → two `QueryHits` with matching `query` text.
  - `test_rare_term_found_by_bm25_and_fused`: a chunk with `zyxquartz`; query `"zyxquartz"` → that chunk first in `bm25` and present in `fused`.
  - `test_dense_finds_its_vector`: dense list starts with the chunk whose vector was used.
  - `test_fused_score_is_rrf_of_both_lists`: for every fused hit, score ≈ `Σ 1/(RRF_K + position)` over the lists containing it (0-based position, Qdrant's formula; confirm against the server and keep whichever base it uses).
  - `test_hits_resolve_to_chunks`: every `chunk_id` in the three lists is a key of `chunks`, with filename and pages from the indexed chunk.
  - `test_stopword_only_query_has_empty_bm25`: query `"what is it"` → `bm25 == []`, `fused` ids equal `dense` ids.
  - `test_unreachable_qdrant_raises_unavailable`: client on `http://127.0.0.1:1` → `RetrievalUnavailableError`, query text not in message.
  - `test_missing_collection_raises_retrieval_error`.
- [ ] **Step 2: Run** `make up` then `uv run pytest tests/engine/adapters/test_qdrant_search.py -m integration -q` → FAIL.
- [ ] **Step 3: Implement** `search`: build per query `[dense, bm25, fused]` `QueryRequest`s (`with_payload=models.PayloadSelectorExclude(exclude=[EMBEDDING_TEXT_FIELD])`), one `query_batch_points`, split responses in triples, validate each point's payload into `RetrievedChunk` (malformed → `RetrievalError` naming the point id).
- [ ] **Step 4: Run** → PASS, and `uv run pytest tests/engine/adapters/test_qdrant_index.py -m integration -q` still passes.

### Task 4: Docs and gate

**Files:** `docs/STACK.md` ("Hybrid retrieval" row: three lists per query in one batch, RRF `k=60`, multi-query merge by summed RRF, version pre-filter), `docs/DESIGN.md` ("Calls made after the builder check": version filter, all three lists returned), `docs/DESIGN.md` chat step 3 ("pre-filtered by the selected documents' indexed versions").

- [ ] **Step 1:** Update the docs.
- [ ] **Step 2:** `/clean-code:review <changed files> --fix` until `approve`; then `make check` and `make test-integration` → all pass.

## After approval

Logical commits (e.g. `feat(engine): add query embedding and retrieval errors`, `feat(engine): add the hybrid retrieval stage`, `feat(engine): add qdrant hybrid search`, `docs: add hybrid retrieval spec and plan`), push `task/09-hybrid-retrieval`, open a ready PR, wait for it. After merge: switch to `main`, pull, delete the branch locally and remotely, tick task 9 in `docs/PROGRESS.md`, commit `docs: mark task 9 done`, push.
