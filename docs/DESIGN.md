# doctrace — Design

Date: 2026-12-21 · Stack: [`docs/STACK.md`](STACK.md) (authoritative for tool choices)

## Intent

A portfolio piece that shows a modern, end-to-end RAG pipeline built the way the
AI-engineering ecosystem builds one in 2026. A user uploads a text-based PDF and
chats with it. The audience is a reviewer (hiring manager, engineer): what must
impress them first is **pipeline visibility** — every stage is inspectable,
traced and measured — and second, a clean chat UI.

## Goals

1. Cover all eight stages: preprocessing, ingestion & indexing (incremental),
   query transformation, hybrid retrieval with metadata pre-filtering,
   post-retrieval (rerank, dedup, compression), guardrails, augmented generation
   (citations, grounding, memory), evaluation & observability.
2. Every stage is a separate, small, tested module with typed input/output.
3. Every answer exposes its full trace in the UI and in Langfuse.
4. Offline evaluation is reproducible with one command and produces a report.
5. `docker compose up` brings up the whole system; it runs fully offline after
   the first model download.
6. Best practices throughout (stated by the author as a strict rule).

## Non-goals

OCR / scanned PDFs · non-PDF formats · auth, accounts, multi-user · horizontal
scaling · cloud LLM APIs · agents / tool use · fine-tuning.

## Anti-goals (failure even if it "works")

- A black box: an answer whose retrieval, scores and prompt can't be inspected.
- Answers without citations, or citations that don't point to a real page.
- Framework magic hiding a stage (see decision 2 in STACK.md).
- Any internet dependency at runtime.
- Demo-quality code: no tests, no types, hard-coded config.

## Constraints

- Python only. FastAPI (API) and Streamlit (UI) are the author's choices.
- Laptop: i7-13620H (16 threads), 30 GB RAM, RTX 4070 Laptop 8 GB VRAM, ~70 GB
  free disk. Docker 29 + Compose v5; NVIDIA Container Toolkit installed but the
  Docker NVIDIA runtime is not yet configured.
- LLM via the official `ollama/ollama` container with GPU passthrough.

## Pipeline behavior

### Ingestion (upload → indexed)

1. Upload via UI → `POST /documents` (PDF only; validate MIME + magic bytes,
   size cap configurable, default 50 MB). Returns a document id and status
   `queued` immediately; processing runs in the background; UI polls
   `GET /documents/{id}` and lists documents with `GET /documents`.
   `DELETE /documents/{id}` removes a document, its versions and its points, and
   answers `409` while one of its versions is processing.
2. **Dedup at document level:** SHA-256 of the file. Same hash already indexed →
   return the existing document, no work.
3. **Parse** with Docling (OCR off). A PDF with no extractable text fails with a
   clear status `failed: no text layer (scanned PDFs are not supported)`.
4. **Clean/normalize:** Unicode NFKC, de-hyphenate line breaks, collapse
   whitespace, drop repeating headers/footers and page numbers.
5. **Chunk** with Docling HybridChunker sized to the embedding model's
   tokenizer. Each chunk carries: `document_id`, `filename`, `page_start`,
   `page_end`, `section_path`, `chunk_index`, `content_hash`.
6. **Incremental update:** re-uploading a changed version of the same filename
   creates a new document version; only chunks whose `content_hash` is new are
   embedded (an unchanged chunk reuses the previous version's vector, matched by
   hash); the previous version's points are deleted after the cutover. Every point
   is tagged with its `version_id`, and its id is `uuid5(version_id, chunk_index)`,
   so retries are idempotent.
7. **Embed** dense (Qwen3-Embedding-0.6B via Ollama) and upsert to Qdrant (named
   vector `dense`; BM25 full-text index on `embedding_text`; UUID payload indexes on
   `document_id` and `version_id`). Record status, counts and timings in Postgres.

### Chat (question → cited answer)

Each step below is a stage module and an OpenTelemetry span.

1. **Input guardrails:** a prompt-injection classifier (ProtectAI DeBERTa v3 by
   default) → block with a polite refusal. Presidio detects PII in the question (see "PII policy").
2. **Query transformation** (one structured-output LLM call):
   - route: `document_question` | `chitchat` | `out_of_scope`
   - standalone rewrite using conversation history
   - 2–3 expansion queries
   Chit-chat answers briefly without retrieval; out-of-scope refuses.
3. **Hybrid retrieval:** for each query, dense + BM25 prefetch (top 20 each),
   pre-filtered by the selected documents' indexed versions, fused with RRF in
   Qdrant; merge results across queries (summed RRF scores, top 30).
4. **Post-retrieval:** dedup by chunk id and near-duplicate text; cross-encoder
   rerank (bge-reranker-v2-m3) → keep top 5; drop chunks below a relevance
   threshold; compress by trimming each chunk to the sentences relevant to the
   query.
5. **Relevance gate:** if nothing passes the threshold → "The document doesn't
   cover this" (no generation).
6. **Generation:** system prompt + numbered sources + history (last N turns,
   token-budgeted) → Qwen3.5 9B, streamed to the UI. The model must cite
   `[n]` after each claim and answer only from sources.
7. **Output guardrails** (after the stream ends): citation check (every `[n]`
   exists) and grounding check — **one** batched structured-output judge call
   that rates every cited sentence against its source. Sent as a final SSE
   `verdict` event; the UI flags unsupported sentences, never silently removes
   them. Presidio scans the answer for telemetry redaction (see "PII policy").
8. Persist turn (question, answer, citations, trace id) in Postgres.

### PII policy

Everything runs locally and the user uploaded the document themselves, so PII
in the question, the prompt or the answer never leaves the machine. Redacting
it there would break legitimate questions ("What did John Smith decide?").
PII redaction therefore protects **telemetry**: Presidio redacts emails, phone
numbers, credit cards, IBANs, national ids and IP addresses in Langfuse traces
and logs. Person names are not redacted. Retrieval, prompts and stored turns
use the text as typed. The inspector shows which entities were detected.

### Citations

`[n]` maps to a chunk; the UI shows filename + page range and the chunk text on
click. Citation numbers in the answer must match the sources list.

## UI (Streamlit)

- **Sidebar:** upload, document list with ingestion status, document selector
  (the metadata filter), new conversation.
- **Chat pane:** streamed answers with clickable `[n]` citations.
- **Pipeline inspector** (expander under each answer), one section per stage:
  guardrail verdicts and scores; route + rewritten + expanded queries; dense,
  BM25 and fused hit lists with scores; reranked list with scores and what was
  dropped and why; the final prompt; grounding results; per-stage latency and
  token counts; link to the Langfuse trace.
- **Evaluation page:** latest eval report (metrics table, per-question drill-down).

## API (FastAPI)

`POST /documents` · `GET /documents` · `GET /documents/{id}` ·
`DELETE /documents/{id}` · `POST /chat` (SSE stream: token events, then a final
event with citations + inspector payload) · `GET /conversations/{id}` ·
`GET /health/live` · `GET /health/ready` (checks Ollama, Qdrant, Postgres) · `POST /eval/runs` ·
`GET /eval/runs/{id}`.

## Evaluation & observability

- **Golden set:** a bundled sample text PDF plus ~30 synthetic Q&A pairs
  generated once (Ragas test-set generation with the local LLM), cleaned up by
  the builder, reviewed once by the author, and committed as JSON. Gold
  evidence is labeled as **page + exact text span**, not chunk ids, so the
  set stays valid when chunking is tuned; a retrieved chunk counts as relevant
  when it overlaps a gold span.
- **Metrics:** retrieval — recall@k, precision@k, MRR, computed by span
  overlap; generation — Ragas faithfulness, answer relevancy, context
  precision, context recall (local LLM as judge). Results saved as a report
  (JSON + Markdown) and pushed to Langfuse as scores.
- **Run:** `docker compose run --rm api python -m doctrace.eval` and from the
  UI's evaluation page.
- **Online:** OTel spans per stage → Langfuse; latency per stage, tokens in/out,
  estimated cost (configurable $/token, default 0 for local); structured JSON
  logs with trace id correlation.

## Engineering

- uv, ruff, ty, pytest; multi-stage Dockerfiles, non-root, healthchecks,
  pinned image tags, named volumes (models, Qdrant, Postgres, Langfuse).
- Config via pydantic-settings; `.env.example` documents every variable.
- Tests: unit per stage (LLM calls behind an interface, faked in unit tests);
  integration tests against compose services; an end-to-end smoke test that
  ingests the sample PDF and asks one question.
- GitHub Actions: lint, type-check, unit tests, image build.
- **GPU optional for reviewers:** `compose.yaml` reserves the NVIDIA GPU for
  Ollama; `compose.cpu.yaml` is an override that drops the reservation so
  anyone can run it on CPU (slower). The README documents both.
- Models are pulled once by an init step (`ollama pull` + Hugging Face download
  into a volume) and never fetched at runtime.
- README with an architecture diagram, setup (incl. the
  `nvidia-ctk runtime configure` step, and an optional HF token only for the gated
  Prompt Guard 2) and
  screenshots of the inspector.

## Calls made after the builder check (author: Claude)

- **Injection model is configurable.** Default `protectai/deberta-v3-base-prompt-injection-v2`
  (public, no account needed). Llama Prompt Guard 2 is a switch of the
  `DOCTRACE_INJECTION_*` settings, with `HF_TOKEN` passed from the shell for its gated
  download. The init step fails with a clear message, never silently, if the download fails.
- **Multi-document chat is in scope.** A conversation is scoped to one or more
  selected documents (a Qdrant filter on their indexed `version_id`s, so readers
  never see a half-written version); each source shows its filename + pages.
- **Citations survive re-indexing.** Each persisted turn snapshots its cited
  chunk text, filename and pages in Postgres, so old conversations still resolve
  after a document is updated or deleted.
- **Latency budget: ~2 LLM calls in the hot path.** Routing, rewrite and expansion
  are one structured-output call; generation is the second. The grounding check
  runs right after the stream ends and updates the inspector (answer appears
  first, verdict a moment later). Target: first token < 5 s, full answer < 20 s
  on the author's laptop. Ragas judging happens only in offline eval.
- **BM25 runs on Qdrant's full-text index** (`scoring: bm25`, Qdrant v1.20+), not
  on client-side sparse vectors: Qdrant computes the real average document length
  from the data, there is no model to keep offline and nothing extra to embed or
  store, and a hybrid query still fuses it with the dense prefetch through RRF.
- **Routing errs towards searching.** Under doubt the router picks `document_question`:
  a false refusal is worse than one wasted retrieval, and the relevance gate catches
  questions the documents don't cover.
- **One `num_ctx` for every chat call** (`DOCTRACE_LLM_CONTEXT_TOKENS`), so Ollama
  never reloads the model between the two hot-path calls.
- **Retrieval returns all three lists, not just the fused one.** For every query, one
  batched Qdrant request returns the dense, BM25 and RRF-fused hits (RRF `k = 60`), so
  the inspector shows what each search found and how fusion ranked it. Merging across
  queries sums each chunk's fused scores, which is RRF over every list of every query.

## Left to the builder

Module layout, prompt wording, exact thresholds and top-k values (tuned against
the eval set), the sample PDF choice, DB schema and migrations tool, Streamlit
component details, and the exact pinned versions.
