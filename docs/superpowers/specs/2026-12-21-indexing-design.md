# Task 5 — Indexing: design

Date: 2026-12-21 · Parent design: [`docs/DESIGN.md`](../../DESIGN.md) · Stack: [`docs/STACK.md`](../../STACK.md)
· Previous task: [document processing](2026-12-21-document-processing-design.md)

## Intent

Make a document version's chunks searchable: embed them, write them to Qdrant,
and do it incrementally, so a re-uploaded document re-embeds only the chunks whose
text changed. This is the second half of ingestion (DESIGN "Ingestion", steps 6–7).
Task 6 wires it to the upload endpoint and Postgres; task 9 searches what it writes.

Pipeline visibility is the top priority, so the stage returns a typed result that
shows what it did (chunks reused, embedded, written, and where the time went).

## Goals

1. An **indexing stage** (`doctrace.engine.stages.indexing`) with Pydantic input and
   output, one OpenTelemetry span (`ingestion.index`), and unit tests on fakes.
2. **Atomic cutover between versions.** Chat never sees a mix of an old and a new
   version's chunks (see "Versions and cutover").
3. **Incremental:** a chunk whose `content_hash` exists in the previous version
   reuses that point's dense vector; only new hashes are sent to the embedding model.
4. **Idempotent retries:** deterministic point ids, so re-running the stage for a
   version overwrites the same points and never duplicates them.
5. **Hybrid-ready collection:** a named dense vector `dense` plus a BM25 full-text
   index, and keyword payload indexes on `document_id` and `version_id`, created
   idempotently.
6. Operations task 6 needs after the cutover: delete one version's points, delete a
   whole document's points; each returns how many points it removed.

## Non-goals (this task)

- Upload, dedup, background jobs, the Postgres status flip, `chunks_embedded` /
  `chunks_deleted` writes: task 6. It calls this stage and the delete operations.
- Query embedding and hybrid search: task 9 (it reuses the embedder port, adding
  a query method with Qwen3's query instruction).
- A cleanup sweep for points of failed or superseded versions left behind by a
  crash: task 6, which owns version statuses (see "Failure handling").

## Anti-goals

- A chat answer built from two versions of the same document.
- Re-embedding unchanged text.
- A point without the payload a citation needs (filename, pages, text).
- Any network call except to the compose services (Ollama, Qdrant).

## Decisions that change DESIGN.md / STACK.md (my calls, following best practice)

**1. BM25 runs on Qdrant's full-text index, not on fastembed sparse vectors.**
Qdrant v1.20 (our image is v1.20.4) added BM25 scoring to the full-text payload
index, and Qdrant's docs now recommend it over client-side BM25 sparse vectors:
Qdrant computes the real average document length from the data (fastembed assumes
a fixed one), there is no model to download or keep offline, nothing extra to
embed or store per chunk, and a hybrid query still fuses it with the dense
prefetch through RRF (`TextQuery` on the indexed field). This drops fastembed
(and onnxruntime) from the stack. STACK.md "Sparse / keyword", DESIGN.md
ingestion step 7 and the "BM25 vectors come from fastembed" call, and CLAUDE.md's
library list are updated in this task. Planning verifies that one text index can
combine BM25 scoring with the English stemmer and stopwords.

**2. Point ids are `uuid5(version_id, chunk_index)`, and every point carries its
`version_id`.** DESIGN.md said "derived from document + content hash". That id
can't work with an atomic cutover (one point can't belong to two versions with
different page numbers) and collides when a PDF contains the same chunk text
twice. Ids from version + position stay deterministic, so retries remain
idempotent. DESIGN.md step 6 is updated, and so is its multi-document call
("the Qdrant `document_id` filter"): retrieval filters on `version_id`.

## Versions and cutover

Qdrant has no transactions, so the switch happens where there is one: Postgres.

1. Task 6 creates version N+1 (`processing`) and calls the indexing stage with
   `version_id = N+1` and `previous_version_id = N` (the current `indexed`
   version, or none).
2. The stage writes **every** chunk of N+1 as a new point tagged `version_id = N+1`.
   Version N's points are untouched, so chat keeps answering from N.
3. Task 6 flips statuses in one Postgres transaction: N → `superseded`,
   N+1 → `indexed`. This is the cutover.
4. Task 6 deletes version N's points (`delete_version(N)`), recording the count in
   `chunks_deleted`.
5. Retrieval (task 9) filters on `version_id ∈ {indexed versions of the selected
   documents}`, read from Postgres, never on `document_id` alone. Readers therefore
   move from all-N to all-N+1 in one step.

Between steps 2 and 4 both versions' points exist. That is invisible to chat
(filter) and only skews BM25 corpus statistics slightly for a few seconds.

## Incremental re-indexing (inside the stage)

1. If `previous_version_id` is set, scroll that version's points (filter on
   `version_id`, payload `content_hash` only, `dense` vector) into a map
   `content_hash → dense vector`.
2. Chunks whose hash is in the map reuse its vector, but only if that point's
   `embedding_model` payload equals the current model (my call: a same-size
   model swap would otherwise mix two models' vectors silently). The rest are embedded in
   batches (`DOCTRACE_EMBED_BATCH_SIZE`, default 32) through the embedder port.
3. All points are upserted in batches with `wait=True`.
4. If the previous version's points are already gone (deleted, never indexed),
   the map is just smaller and more chunks are embedded; never an error.

The BM25 side needs no reuse logic: Qdrant indexes the `embedding_text` payload
field on upsert.

## Qdrant collection

One collection, `DOCTRACE_QDRANT_COLLECTION` (default `chunks`), created by an
idempotent `ensure_collection()` (task 6 calls it at API startup; this task's
integration tests call it):

| Part | Config |
|---|---|
| `dense` named vector | size `DOCTRACE_EMBEDDING_DIMENSIONS` (default 1024, Qwen3-Embedding-0.6B), cosine |
| `embedding_text` | full-text index, word tokenizer, lowercase, BM25 scoring, English stemmer and stopwords (my call: the eval set and sample PDF are English) |
| `document_id`, `version_id` | keyword (UUID) payload indexes |

If the collection exists with a different dense size, `ensure_collection()` fails
with a clear error naming both sizes (a changed embedding model needs a re-index,
never silent garbage). The stage also checks every embedding's length against
the configured size.

**Point payload:** `document_id`, `version_id`, `filename`, `chunk_index`, `text`,
`embedding_text`, `section_path`, `page_start`, `page_end`, `token_count`,
`content_hash`, `embedding_model`. Everything a citation and the inspector need is in Qdrant, so
retrieval needs no second lookup per hit.

## Embedding

Qwen3-Embedding-0.6B via Ollama's batch endpoint (`/api/embed`, a list of inputs
per call), through the official `ollama` Python client. Documents are embedded
**without** an instruction prefix; Qwen3's instruction applies only to queries
(task 9). The model name comes from the existing `DOCTRACE_EMBEDDING_MODEL`.
Calls pass `truncate=False` (my call): Ollama truncates silently by default, and
oversized chunks exist (`oversized_chunk_count`), so an input over the model's
context fails loudly as an `IndexingError` instead of embedding a cut-off text.

## Module layout

```
src/doctrace/engine/
  ports/embedder.py             DenseEmbedder Protocol: embed_documents(texts) -> list[list[float]]
  ports/vector_index.py         VectorIndex Protocol: dense_vectors_by_hash, upsert,
                                delete_version, delete_document; ChunkPoint, StoredVector models
  stages/indexing/              models.py (IndexInput, IndexResult) + stage.py
  adapters/ollama/embedder.py   OllamaEmbedder (implements DenseEmbedder)
  adapters/qdrant/index.py      QdrantVectorIndex (implements VectorIndex, ensure_collection)
```

`IndexInput`: `version_id`, `previous_version_id | None`, `chunked: ChunkedDocument`.
`IndexResult`: `version_id`, `point_count`, `reused_count`, `embedded_count`,
`embed_ms`, `upsert_ms`. The span carries the same numbers as attributes; a
structlog line records them with the document and version ids.

Clients are synchronous, like the other stages (task 6 runs the ingestion
pipeline off the event loop).

**Architecture contracts:** `qdrant_client` and `ollama` are protected modules,
importable only by `adapters.qdrant` and `adapters.ollama`; `stages.indexing`
joins the "Stages are independent" contract.

## Settings

`ollama_url`, `qdrant_url` and `qdrant_api_key` move from `ApiSettings` into a new
`IndexingSettings(EngineSettings)`, so each variable is defined once; `ApiSettings`
gains them by inheriting from `IndexingSettings` (the API runs the engine from
task 6). `EngineSettings` itself stays free of service settings (my call), so
`make models` and the document-processing tests keep working without a Qdrant
key. The container-secrets setup (`secrets_dir`) moves to `CoreSettings` so the
engine reads `qdrant_api_key` from `/run/secrets` too. New variables, in
`.env.example` and `.env`:

| Variable | Default | Meaning |
|---|---|---|
| `DOCTRACE_QDRANT_COLLECTION` | `chunks` | Qdrant collection holding every chunk |
| `DOCTRACE_EMBEDDING_DIMENSIONS` | `1024` | Dense vector size of `DOCTRACE_EMBEDDING_MODEL` |
| `DOCTRACE_EMBED_BATCH_SIZE` | `32` | Chunks per Ollama embed call |
| `DOCTRACE_UPSERT_BATCH_SIZE` | `128` | Points per Qdrant upsert |

`DOCTRACE_EMBEDDING_MODEL` (already in `.env.example`, read only by compose so
far) becomes an `IndexingSettings` field.

## Dependencies

Added to the `engine` extra, exact pins checked at planning time for Python 3.14
wheels: `qdrant-client` (1.20.x, matching the server minor), `ollama` (0.6.x).
fastembed is **not** added.

## Failure handling

- Ollama or Qdrant errors propagate as a typed `IndexingError` with the failing
  step; task 6 marks the version `failed`. Points already written for that
  version are harmless (no reader filters on a non-`indexed` version) and are
  removed by task 6's `delete_version` on failure and by its startup sweep.
- Retrying the stage for the same version overwrites its points (same ids).

## Testing

- **Unit (fakes):** reuse by hash, embed only new hashes, no previous version,
  previous version missing in Qdrant, duplicate chunk text within one version,
  deterministic ids, batching, dimension mismatch, span attributes and result.
- **Integration (`@pytest.mark.integration`, real Qdrant + Ollama):**
  `ensure_collection` is idempotent and rejects a size mismatch; index v1, index
  v2 with one changed chunk → only that chunk embedded; a BM25 `TextQuery` and a
  dense query filtered by `version_id` return only that version's points;
  `delete_version` / `delete_document` return correct counts.

## Left to the builder

Exact pins, batch sizes after a quick measurement, Qdrant client timeouts, the
fake implementations, and log wording.
