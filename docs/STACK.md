# doctrace — Tech Stack

**Constraints:** Python only · one `make up` · fully offline after the first model download ·
runs on the author's laptop (i7-13620H, 30 GB RAM, RTX 4070 Laptop 8 GB VRAM).

## Services (docker compose)

| Service | Image | Role |
|---|---|---|
| `app` | custom (Python 3.14, uv) | Streamlit UI running the whole pipeline in-process |
| `ollama` | `ollama/ollama:0.40.25` (GPU; `compose.cpu.yaml` for CPU only) | Chat and embedding models |
| `qdrant` | `qdrant/qdrant:v1.20.4-unprivileged` | Dense vectors, BM25 full-text index, RRF fusion |
| `ollama-init`, `models-init` | one-shot | Pull/download every model once |

## Pipeline

| Step | Choice | Why |
|---|---|---|
| Parse | Docling, OCR off | Keeps headings, tables and page numbers |
| Chunk | Docling HybridChunker, 512 tokens of the embedding tokenizer | Chunks follow the document's structure |
| Embed | Qwen3-Embedding 0.6B via Ollama | Strong and small |
| Index + BM25 | Qdrant full-text index with `scoring: bm25` | Hybrid search without a second engine or sparse model |
| Input guardrail | `protectai/deberta-v3-base-prompt-injection-v2` (CPU) | Public, small, no account needed |
| Query rewrite | One Ollama structured-output call | History-aware rewrite + multi-query expansion |
| Hybrid retrieval | Dense + BM25 per query, RRF (`k = 60`) in one Qdrant call | Semantic and exact-term matches |
| Rerank | `BAAI/bge-reranker-v2-m3` cross-encoder (CPU) | Standard baseline, keeps VRAM for the LLM |
| Generate | Qwen3.5 9B via Ollama, numbered sources, `[n]` citations | Best 8 GB model for RAG in 2026 |
| Output guardrails | Citation check + LLM grounding judge | Flags unsupported answers |
| Visibility | A `Trace` of every step shown in the UI | No tracing backend to run |

No RAG framework: each step is a few lines around a focused library.

## Engineering

| Concern | Choice |
|---|---|
| Packaging | uv, one package in `src/doctrace`, one lockfile; Torch from the CPU-only index (the GPU is Ollama's) |
| Lint / format / types | ruff (all rules), ty |
| Tests | pytest, unit tests of the pure logic |
| Config | pydantic-settings, `.env.example` |
| Git hooks | pre-commit: ruff + gitleaks on commit, `make check` on push |
| Container | multi-stage uv build, non-root user, healthcheck, images pinned by tag + digest, loopback-only ports |

## VRAM budget (8 GB)

Qwen3.5 9B (~6.6 GB) and Qwen3-Embedding (~0.6 GB) on the GPU; the reranker, the injection
classifier and Docling on the CPU.
