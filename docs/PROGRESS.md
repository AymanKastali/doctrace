# doctrace — Progress

One line = one task = one PR, in build order. Details live in the
[design](DESIGN.md) and [stack](STACK.md).

- [x] 1. Foundation: uv, ruff, ty, pytest, Makefile, pre-commit hooks
- [x] 2. Compose stack: Ollama, Qdrant, model init step, GPU/CPU overrides, healthchecks
- [x] 3. App database (removed in task 10)
- [x] 4. Document processing: Docling parse (no OCR), HybridChunker with page metadata
- [x] 5. Indexing: dense embeddings + BM25, Qdrant upsert
- [x] 6. Ingestion API (removed in task 10)
- [x] 7. Input guardrails: prompt-injection classifier
- [x] 8. Query transformation: history-aware rewrite, multi-query expansion
- [x] 9. Hybrid retrieval: dense + BM25, RRF fusion
- [x] 10. Simplify: one Streamlit app running every step (rerank, generation with `[n]` citations, citation + grounding checks included), trace shown in the UI
- [ ] 11. Local models: run every model locally, all of them, not in Docker (dockerizing them with official images like TEI and docling-serve was explored and dropped)
- [ ] 12. Offline eval: a sample PDF with a few reviewed Q&A pairs, retrieval hit rate + grounding rate, one command
- [ ] 13. README: architecture diagram and screenshots
