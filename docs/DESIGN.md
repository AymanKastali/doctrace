# doctrace — Design

Stack and the reasons behind each choice: [`STACK.md`](STACK.md).

## Intent

A portfolio piece: upload a text-based PDF, chat with it, and see every step of a modern RAG
pipeline. It is kept as small as it can be while still doing every step for real, so a
reader can follow the whole pipeline in an afternoon. **Pipeline visibility first**, a clean
chat UI second.

## Goals

1. Every modern RAG step, each in its own small module (`src/doctrace/steps/`).
2. Every answer shows its trace: each step's output and timing, in the UI.
3. Every answer cites `[n]` → chunk → filename + page.
4. `make run` starts Qdrant and the app (Ollama must be running); it runs offline after the
   first model download.

## Non-goals

OCR / scanned PDFs · non-PDF formats · auth, multi-user · scaling · cloud LLM APIs · agents ·
an HTTP API · a database beyond Qdrant · tracing backends.

## Anti-goals

- A black box: an answer whose retrieval, scores and prompt can't be inspected.
- Answers without citations, or citations that don't point to a real page.
- A RAG framework hiding a step.
- Over-engineering: layers, ports, options or infrastructure the pipeline doesn't need.

## The pipeline

One Streamlit process runs it (`pipeline.py`); each step is recorded in a `Trace` that the UI
shows under the answer.

### Ingestion (sidebar: upload → "Index it")

1. **Parse** (`parse.py`): Docling, OCR off. A PDF with no text layer is refused.
2. **Chunk** (`chunk.py`): Docling HybridChunker, structure-aware, 512 tokens counted with
   the embedding model's tokenizer; each chunk is prefixed with its headings and knows its page.
3. **Embed** (`embed.py`): Qwen3-Embedding 0.6B via Ollama.
4. **Index** (`index.py`): Qdrant, one dense vector per chunk plus a BM25 full-text index on
   its text. Re-uploading a filename with new content replaces its chunks; the same file
   under the same name can't be indexed twice. Questions wait until a document is indexed.

### Question → cited answer

1. **Input guardrail** (`guard_input.py`): a prompt-injection classifier; a confident hit is
   refused.
2. **Query rewrite** (`rewrite.py`): one structured-output LLM call turns a follow-up into a
   standalone question (using the last 3 turns) and adds up to 3 alternative phrasings.
3. **Hybrid retrieval** (`retrieve.py`, `index.py`): for every query, a dense and a BM25
   search, all fused with Reciprocal Rank Fusion in one Qdrant call (duplicates merge); top 20.
4. **Rerank** (`rerank.py`): bge-reranker-v2-m3 cross-encoder on CPU; keeps the top 5 with
   relevance ≥ 0.1. **Relevance gate:** none left → "not found", no LLM call.
5. **Generate** (`generate.py`): numbered sources labelled with file and page; the model
   answers only from them and cites `[n]` after each sentence.
6. **Output guardrails** (`verify.py`): every `[n]` must point to a real source, else the
   answer is replaced by a refusal; then an LLM judge checks every claim is supported, and
   the UI warns when one is not.

## Testing

Model calls stay thin; the logic around them (rerank selection, citation check, prompt
building, query dedup, rewrite fallback, injection decision, trace) is pure and unit-tested.
