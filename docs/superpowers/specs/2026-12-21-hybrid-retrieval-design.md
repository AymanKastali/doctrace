# Task 9 — Hybrid retrieval: design

Date: 2026-12-21 · Parent design: [`docs/DESIGN.md`](../../DESIGN.md) · Stack: [`docs/STACK.md`](../../STACK.md)
· Previous task: [query transformation](2026-12-21-query-transformation-design.md)

## Intent

Find the chunks that may answer a question (DESIGN "Chat", step 3). Task 8 gives
1–4 `queries` (the standalone question first, then the expansions). For each query
this stage runs a **dense** search and a **BM25** search (top 20 each), both
restricted to the selected documents, and fuses the two lists with **RRF in Qdrant**.
It then merges the fused lists from all queries into one ranked candidate list for
post-retrieval (task 10).

Pipeline visibility comes first. The inspector shows the **dense, BM25 and fused hit
lists with their scores for every query**, plus the merged candidates, so the
stage's output holds all of them, not just the final list.

Task 13's chat API runs the stage for `document_question` turns. This task builds
the stage, the query embedding, the search port and its Qdrant adapter, the
settings and the docs.

## Goals

1. A **hybrid retrieval stage** (`doctrace.engine.stages.retrieval`): queries + the
   indexed version ids of the selected documents in, `RetrievalResult` out. One span,
   `chat.retrieval`.
2. **Query embedding** on the existing `DenseEmbedder` port, with Qwen3-Embedding's
   query instruction. Every query is embedded in one batched call.
3. A **hybrid search port** and its Qdrant implementation: for every query, the
   dense, BM25 and fused lists come back from **one** `query_batch_points` round trip.
4. **Every hit is traceable to a chunk** (filename, pages, section, text) for the
   inspector and for task 11's citations.
5. `.env.example`, `.env`, `docs/STACK.md` and `docs/DESIGN.md` reflect the new
   settings and decisions.

## Non-goals (this task)

- Dedup by near-duplicate text, reranking, relevance threshold, compression and the
  relevance gate: task 10.
- Resolving selected document ids to their indexed version ids, and calling the stage
  from an endpoint: task 13 (Postgres knows which versions are `indexed`).
- Score thresholds on dense or BM25 scores. Raw scores from the two searches are not
  comparable, and the reranker's threshold (task 10) is the one that decides relevance.
- Weighted RRF, DBSF, or tuning `k` per collection: the eval (task 18) may revisit.

## Anti-goals

- A chunk from an unselected document, or from a version that is not `indexed`,
  among the results.
- A query, chunk text or filename in a span attribute or a log line (telemetry
  carries counts, limits and timings only, same rule as tasks 7 and 8).
- One Qdrant round trip per query or per search kind (latency budget).
- Hit lists the UI cannot resolve to a chunk.

## Decisions

The user asked for best practice throughout and left the calls to me. Every item
below is my call.

### Filtering

1. **Pre-filter on `version_id`, not `document_id`.** The indexing design
   (decision 2 and the "cutover" steps) makes a new version's points invisible until
   Postgres marks it `indexed`. Filtering on `document_id` would leak a half-indexed
   version's points during re-indexing. The input therefore carries
   `version_ids` (at least one). Task 13 resolves the selected documents to their
   `indexed` versions.
2. **The filter sits on every search, inside each prefetch and on the dense and
   BM25 lists**, so Qdrant applies it during the search (filterable HNSW, filtered
   BM25), not to a top-k list afterwards. `version_id` already has a UUID payload index.

### Query embedding

3. **`DenseEmbedder.embed_queries(texts)`**, next to `embed_documents`. The Ollama
   adapter prefixes each query with Qwen3-Embedding's instruction format,
   `Instruct: <task>\nQuery: <text>`, with the task
   `Given a question, retrieve passages from a document that answer it`.
   Documents stay unprefixed, as the model card says. All queries go in one `embed`
   call, with `truncate=False` like documents.
4. **Query embedding failures are retrieval failures, not indexing failures.**
   `embed_queries` raises `RetrievalUnavailableError` / `RetrievalError` (below), so a
   chat failure never looks like a `DocumentProcessingError`, the same reason task 8
   made `LanguageModelError`.

### Search

5. **One batch, three requests per query.** For query *i*:
   - dense: `query=<vector>`, `using="dense"`, `limit=prefetch_limit`, filter;
   - BM25: `query=TextQuery(text=<query>)`, `using="embedding_text"`,
     `limit=prefetch_limit`, filter;
   - fused: the same two as `prefetch`es, `query=RrfQuery(rrf=Rrf(k=60))`,
     `limit=prefetch_limit`.
   All `3 × n` requests go in a single `query_batch_points` call. The fused request
   repeats the two searches on the server, which is cheap for a single-user corpus
   and keeps fusion in Qdrant (DESIGN, STACK decision 1) instead of hand-rolling it.
   The separate dense and BM25 lists exist for the inspector.
6. **`prefetch_limit` = 20** (`DOCTRACE_RETRIEVAL_PREFETCH_LIMIT`), as DESIGN says.
   It is a setting because the eval (task 18) tunes it.
7. **RRF `k` = 60**, set explicitly, not left to Qdrant's default. 60 is the
   constant from the original RRF paper (Cormack et al., 2009) and the common default
   elsewhere. It keeps a top-ranked hit from one list from swamping agreement between
   the lists. It is a named constant, not a setting, until the eval shows a reason to
   tune it.
8. **Payload comes back on every request** (all fields except `embedding_text`),
   so each list resolves to chunks without a second lookup. The adapter turns each
   point into a `RetrievedChunk`. A point whose payload fails validation is an
   `RetrievalError` naming the point id, never its text.

### Merging across queries

9. **Merged score = the sum of a chunk's fused scores over all queries.** Each fused
   score is already `Σ 1/(k + rank)` over that query's two lists, so the sum is
   exactly RRF over all `2n` ranked lists with the same `k`. Chunks found by several
   queries rise, which is the point of multi-query expansion (RAG-Fusion). Ties keep
   the order of the first query that found the chunk.
10. **Keep the top `candidate_limit` = 30** merged chunks
    (`DOCTRACE_RETRIEVAL_CANDIDATE_LIMIT`). The CPU cross-encoder in task 10 scores
    every candidate, so this bounds its latency. 30 is more than the 20 one query
    returns, so a second query can still add chunks.
11. **Each candidate records which queries found it** (query indexes), so the
    inspector can show why a chunk is there.

### Failure handling

12. **Qdrant or Ollama unreachable** → `RetrievalUnavailableError`; **request
    rejected** (unknown collection, bad filter, model missing) → `RetrievalError`
    (the base). Both propagate. Task 13 answers 503 and 500. Messages carry the
    error type and the step only, never the server's message (it may quote text).
13. **No hits is not an error.** The result has empty lists, and task 10's relevance
    gate answers "The document doesn't cover this".

## Module layout

```
src/doctrace/engine/
  retrieval_errors.py              RetrievalError, RetrievalUnavailableError
  ports/embedder.py                + embed_queries(texts) -> list[DenseVector]
  ports/search_index.py            HybridSearchIndex Protocol:
                                     search(queries: Sequence[SearchQuery], version_ids, limit)
                                       -> list[QueryHits]
                                   SearchQuery (text, dense_vector), RetrievedChunk,
                                   ScoredHit (chunk_id, score), QueryHits
  adapters/ollama/embedder.py      + embed_queries, the query instruction
  adapters/qdrant/index.py         QdrantChunkIndex also implements HybridSearchIndex
  stages/retrieval/
    models.py                      RetrievalInput, Candidate, RetrievalResult
    merge.py                       merge_candidates(...)  (pure, unit-tested)
    stage.py                       RetrievalStage
```

- `ports/search_index.py` is a separate port from `VectorIndex` (interface
  segregation): ingestion never searches, chat never writes. One Qdrant class
  implements both, so they share the client, collection name and payload fields.
- `RetrievedChunk`: the point id (`chunk_id`), `version_id` and the `Chunk` fields
  the UI and citations need (`document_id`, `filename`, `chunk_index`, `text`,
  `section_path`, `page_start`, `page_end`). Not `embedding_text`.
- `QueryHits`: `dense`, `bm25`, `fused`, each a ranked `list[ScoredHit]`, plus
  `chunks: dict[UUID, RetrievedChunk]` holding every chunk any of the three lists
  references, once.
- `RetrievalInput`: `queries: list[str]` (1–4, each a `Question`), `version_ids:
  list[UUID]` (at least one).
- `RetrievalResult`: `query_hits` (the per-query `QueryHits`, with its query text,
  in input order), `candidates: list[Candidate]` (merged and cut, best first),
  `limits` (`RetrievalLimits`: `prefetch_limit`, `candidate_limit`), `rrf_k`, `embedding_model`, `embedding_ms`,
  `search_ms`, `elapsed_ms`.
- `Candidate`: the `RetrievedChunk`, the merged score and `query_indexes`.
- Span attributes and the log line: query count, version count, total dense / BM25 /
  fused hit counts, candidate count, the limits and `k`, the timings, the embedding
  model. No text.

**Architecture contracts:** `stages.retrieval` joins "Stages are independent";
`retrieval_errors` sits beside `documents | questions` in the engine's bottom layer;
the Qdrant contract's guidance names both ports.

## Settings

A `RetrievalSettings` class (on top of `IndexingSettings`, which already holds the
Qdrant connection, collection and embedding model). New fields go in `.env.example`
and `.env`.

| Variable | Default | Meaning |
|---|---|---|
| `DOCTRACE_RETRIEVAL_PREFETCH_LIMIT` | `20` | Hits per search (dense, BM25, fused) per query |
| `DOCTRACE_RETRIEVAL_CANDIDATE_LIMIT` | `30` | Merged chunks passed on to post-retrieval |

## Dependencies

None. `qdrant-client` 1.20.1 has `query_batch_points`, `QueryRequest`, `Prefetch`,
`TextQuery` (with `using` naming the text-indexed payload field) and `RrfQuery` /
`Rrf(k=…)`, checked in the installed client. Qdrant server v1.20.4 serves them.

## Testing

- **Merge (pure):** sums fused scores across queries; a chunk found by two queries
  outranks one found by one with the same rank; ties keep first-seen order; cuts to
  the limit; records query indexes; empty input gives no candidates.
- **Stage (fake embedder, fake search index):** embeds all queries in one call and
  passes the vectors with their texts; passes version ids and the limit; result
  carries every query's lists in order; span and log carry no text; errors propagate.
- **Embedder (fake Ollama client):** queries get the instruction prefix, documents
  don't; one call for all queries; errors map to the retrieval errors.
- **Integration (`@pytest.mark.integration`, real Qdrant and Ollama):** index two
  versions of two documents. A search filtered to one version returns only its
  points in all three lists. An exact rare term is found by BM25 and lands in the
  fused list. A paraphrase with no shared words is found by dense. Every fused
  score equals the `1/(k+rank)` sum over the dense and BM25 lists. The batch holds
  one dense, BM25 and fused list per query, in query order. An unreachable Qdrant
  raises `RetrievalUnavailableError`, a missing collection `RetrievalError`. (The
  Qdrant adapter is tested against the real server, like its indexing methods.)

## Docs

- STACK.md "Hybrid retrieval" row: three lists per query in one batch, RRF `k=60`,
  multi-query merge by summed RRF, version pre-filter.
- DESIGN.md "Calls made after the builder check": the version filter (not document)
  and why the stage returns all three lists.

## Left to the builder

Exact names of fakes and helper functions, log wording, and how the adapter
splits the batch response back into per-query triples.
