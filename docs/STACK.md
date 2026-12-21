# doctrace — Tech Stack

Upload a text-based PDF and chat with it. A portfolio piece that showcases a modern,
end-to-end RAG pipeline, with pipeline visibility as the top priority.

**Constraints:** Python only · one `docker compose up` · fully offline after the first
model download · runs on the author's laptop (i7-13620H, 30 GB RAM, RTX 4070 Laptop 8 GB VRAM).

**Non-goals:** OCR / scanned PDFs · auth / multi-user · horizontal scaling · cloud LLM APIs.

> Status: **decided**. Exact versions are pinned during planning.

---

## Services (docker compose)

| Service | Image | Role |
|---|---|---|
| `api` | custom (Python, uv) | FastAPI: ingestion, chat (streaming), eval endpoints |
| `ui` | custom (Python, uv) | Streamlit: upload, chat with citations, per-answer pipeline inspector |
| `ollama` | `ollama/ollama:0.40.25` (GPU via NVIDIA Container Toolkit; `compose.cpu.yaml` for CPU only) | LLM and embedding inference |
| `qdrant` | `qdrant/qdrant:v1.20.4-unprivileged` | Dense vectors + BM25 full-text index, hybrid search, payload filters |
| `postgres` | `postgres:18.7-trixie` | App data (documents, ingestion status, conversations) in database `app`; Langfuse metadata in database `langfuse` |
| `langfuse` | `langfuse/langfuse` + worker, ClickHouse, Redis, MinIO (shares `postgres`) | Tracing, latency/token/cost, eval scores |

## Pipeline, stage by stage

| Stage | Choice | Why | Main alternative |
|---|---|---|---|
| Preprocessing | Docling (OCR disabled) + text normalization (Unicode NFKC, de-hyphenation, header/footer removal) | Self-hosted RAG default in 2026; preserves headings, tables, page numbers | pymupdf4llm (faster, flatter output, AGPL) |
| Chunking | Docling HybridChunker (structure-aware, tokenizer-aware) with metadata: doc id, page, section path, content hash | Chunks follow document structure; the hash enables incremental re-indexing | Recursive character splitter |
| Embeddings (dense) | Qwen3-Embedding-0.6B (`qwen3-embedding:0.6b`, q8 ≈ 640 MB) via Ollama | Strong quality, small | EmbeddingGemma, bge-m3 |
| Sparse / keyword | BM25 on Qdrant's full-text index (`scoring: bm25`, v1.20+), English stemmer + stopwords | Native hybrid without a second engine; Qdrant computes the real corpus statistics, and there is no sparse model to download or vectors to store | fastembed BM25 sparse vectors · Postgres FTS / ParadeDB `pg_search` |
| Vector DB | Qdrant | Native dense + sparse + RRF fusion + filtering in one query | Postgres + pgvector + ParadeDB (one DB for everything) |
| Query transformation | One Ollama structured-output call (JSON schema via `format`, `think=False`, `temperature=0`): router (doc question / chit-chat / out-of-scope, biased to doc question), history-aware rewrite, 2–3 expansions; invalid output falls back to the original question | Standard pre-retrieval techniques | HyDE |
| Hybrid retrieval | Per query, dense + BM25 prefetch → RRF fusion (`k = 60`), pre-filtered by the selected documents' indexed versions; the dense, BM25 and fused lists of every query come back from one `query_batch_points` call; queries are merged by summing their fused scores (RRF across queries); Qwen3-Embedding's query instruction on queries only | Covers both semantic and exact-term matches; every list stays inspectable | Weighted score fusion |
| Reranking | bge-reranker-v2-m3 cross-encoder (CPU), then dedup and context compression | CPU-friendly standard baseline; keeps VRAM for the LLM | Qwen3-Reranker-0.6B (GPU) |
| Guardrails, input | `protectai/deberta-v3-base-prompt-injection-v2` (public, Apache-2.0, CPU, pinned revision) for injection, Llama Prompt Guard 2 via settings; Presidio + spaCy `en_core_web_sm` for PII detection | No account needed, so anyone can clone and `make models`; Prompt Guard 2 is gated behind Meta's licence. Presidio is the maintained PII standard (LLM Guard archived Jul 2026) | Llama Prompt Guard 2; Guardrails AI, NeMo Guardrails |
| Guardrails, output | Grounding check (claims ↔ cited chunks), PII scan, refusal when retrieval relevance is too low | Blocks ungrounded and out-of-scope answers | Llama Guard (12B, too big for 8 GB) |
| Generation | Qwen3.5 9B (`qwen3.5:9b`) via Ollama (~6.6 GB), raised context window, structured prompt with numbered sources, inline `[n]` citations → page | Most-recommended 8 GB model for RAG in 2026 | Granite 4.1 8B |
| Conversation memory | Per-session history persisted in Postgres and fed into query rewrite | History-aware retrieval | — |
| Orchestration | Hand-rolled stage modules, traced with OpenTelemetry | Every stage visible and inspectable | LlamaIndex |
| Offline evaluation | Synthetic Q&A set from a sample PDF; retrieval metrics (recall@k, precision@k, MRR); Ragas (faithfulness, answer relevance, context precision/recall) with the local LLM as judge; scores pushed to Langfuse | Ragas is the RAG-specific standard | DeepEval |
| Online observability | OpenTelemetry spans per stage → Langfuse; latency, token counts, estimated cost; structured JSON logs | Langfuse is the most-adopted OSS LLM observability tool | Arize Phoenix (single container) |

## Engineering tooling

| Concern | Choice |
|---|---|
| Language | Python 3.14 (`.python-version` pins 3.14.10) |
| Packaging / env | uv, one package (`src/doctrace`): core's dependencies are the base install and `engine`, `api` and `ui` each add an extra, so each image installs only its own; one lockfile; multi-stage Docker builds; Torch (pulled by Docling) comes from the CPU-only PyTorch index: the GPU is reserved for Ollama (see VRAM budget) and the CUDA wheels would add several GB to every environment and image |
| Architecture rules | import-linter contracts in the root `pyproject.toml` (`make imports`) |
| Lint / format | ruff |
| Type checking | ty |
| Config | pydantic-settings, env vars, `.env.example` |
| Background processing | Postgres is the ingestion queue: a `queued` row of `document_versions` is a job, claimed with `FOR UPDATE SKIP LOCKED`; one worker task inside the API process runs the pipeline on a dedicated thread, one PDF at a time; startup recovery re-queues versions left `processing` and sweeps orphaned Qdrant points (hence exactly one API replica). Rejected: FastAPI `BackgroundTasks` (a restart loses the job), Redis + arq/Celery or a worker container (scaling infrastructure, a non-goal) |
| Uploads | FastAPI `UploadFile` with `python-multipart`, behind an ASGI body-size guard (Starlette spools files without a limit); files wait on the `uploads` volume until their version finishes |
| Database access | SQLAlchemy 2.1 ORM (async, psycopg 3) + Alembic migrations, applied by the one-shot `migrate` service (`make migrate` on the host); SQL statements traced by `opentelemetry-instrumentation-sqlalchemy` |
| Tests | pytest (unit per stage, `integration` marker against compose services, `models` marker against the offline models from `make models`), pytest-cov (90 % floor) |
| Tracing | OpenTelemetry SDK; FastAPI requests traced by `opentelemetry-instrumentation-fastapi` |
| Logging | structlog: JSON lines with trace id in containers; rich console rendering and tracebacks locally. stdlib `logging` (uvicorn, libraries) is routed through the same pipeline |
| Task runner | Makefile (`make help`), one target per check |
| Git hooks | pre-commit framework: fast fixers and secret scan on commit; full gate (lint, ty, tests, security) on push |
| Security scans | ruff `S` rules (flake8-bandit), gitleaks (staged changes on commit, whole history on push), pip-audit (known CVEs in locked deps) |
| CI | GitHub Actions: lint, type-check, tests, image build — added as the project's last task |
| Containers | one root `Dockerfile`, a target per app (`api`, `ui`) sharing the builder and runtime stages; multi-stage uv builds, non-root users, healthchecks, named volumes, images pinned by tag + digest; Dockerfiles linted with hadolint (`hadolint-py`), container shell scripts with ShellCheck (`shellcheck-py`), compose files validated with `docker compose config` |

## Code layout

One package in a `src/` layout, `src/doctrace/`, with `tests/` mirroring it. `doctrace.core`
holds settings, logging and tracing; `doctrace.api` and `doctrace.ui` are the apps;
`doctrace.api.persistence` holds the app database's models,
migrations and engine (an import contract keeps SQLAlchemy and Alembic there, plus the
readiness check). `doctrace.engine` is the RAG pipeline: `ports` (interfaces such as
`PdfConverter`, `DenseEmbedder`, `VectorIndex`), `documents` (what stages hand to each other,
and the processing errors), `stages` (one package per stage, independent of each other) and
`adapters` (the only home of Docling, Transformers, the Hugging Face Hub client, the Ollama
client and the Qdrant client). Docling's models and the embedding
tokenizer are downloaded once (`make models` into `models/` on the host, the one-shot
`models-init` service into the `doctrace_models` volume in compose) and loaded from disk.
`doctrace.api.ingestion` holds the upload store, the pipeline that runs the engine's stages
and the ingestion worker; `doctrace.api.documents` the document use cases behind the routes.
Boundaries and the full target architecture:
[foundation design](superpowers/specs/2026-12-21-foundation-design.md#target-architecture-all-tasks).

## VRAM budget (8 GB)

| Component | Where | Approx. |
|---|---|---|
| Qwen3.5 9B (Q4) | GPU (Ollama) | ~6.6 GB |
| Qwen3-Embedding-0.6B (q8) | GPU (Ollama) | ~0.6 GB |
| bge-reranker-v2-m3, injection classifier, Presidio | CPU | — |

Fits, with ~0.8 GB headroom for the KV cache. Verify during planning; if the raised context window doesn't fit, lower `num_ctx` before changing models.

## Decisions

1. **Qdrant over Postgres + pgvector.** Hybrid retrieval is the showcase's centerpiece. Qdrant does dense + BM25 + RRF fusion + filtering natively in one query; pgvector needs a BM25 extension (ParadeDB) or `tsvector` (not BM25) plus fusion hand-written in SQL. Postgres still holds the app's relational data, so each store does what it is best at.
2. **Hand-rolled stages over LlamaIndex.** Visibility is the top priority. A production RAG pipeline is a few hundred lines; owning every stage and tracing it with OpenTelemetry → Langfuse makes each step inspectable, with no framework abstractions in the way. Focused libraries (Docling, Presidio, Ragas, Qdrant client) do the heavy lifting inside each stage.
3. **One Postgres instance, two databases.** Langfuse already needs Postgres; the app gets its own database on the same instance instead of SQLite, so app state is durable, concurrent-safe and backed up with one volume.

## Notes

- The default injection classifier is English-only and targets prompt injection, not jailbreaks.
  It is one layer of three: numbered, delimited sources with "answer only from sources"
  (task 11) and the citation and grounding checks (task 12) are the others. Prompt Guard 2
  (multilingual, jailbreaks) is a settings switch for anyone with access to it.
- Presidio stays offline: its email recognizer uses `tldextract`, which would fetch the Public
  Suffix List over HTTP; the Presidio adapter sets `TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS` empty
  before import, so the bundled snapshot is used.
- Docker shows no NVIDIA runtime yet; GPU passthrough may need `sudo nvidia-ctk runtime configure --runtime=docker`. Until then, `make up-cpu`.
- `qdrant` runs the `-unprivileged` image variant (uid 1000), so it needs no root inside the container.
