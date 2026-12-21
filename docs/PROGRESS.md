# doctrace — Progress

One line = one task = one PR, in build order. Details live in the
[design](DESIGN.md) and [stack](STACK.md).

- [x] 1. Foundation: uv, ruff, ty, pytest, Makefile, pre-commit hooks (pre-push gate), pydantic-settings config, `.env.example`, OpenTelemetry spans, structlog logs with trace id
- [x] 2. Compose stack: Ollama, Qdrant, Postgres, model init step, GPU/CPU overrides, healthchecks
- [x] 3. App database: schema and migrations (documents, versions, conversations, turns)
- [ ] 4. Document processing: Docling parse (no OCR), text normalization, HybridChunker with page/section/hash metadata
- [ ] 5. Indexing: dense + BM25 embeddings, Qdrant upsert, incremental re-indexing
- [ ] 6. Ingestion API: upload, validation, document dedup, background processing, status, delete
- [ ] 7. Input guardrails: Prompt Guard 2 injection check + Presidio PII detection
- [ ] 8. Query transformation: route, history-aware rewrite, multi-query expansion
- [ ] 9. Hybrid retrieval: dense + BM25 prefetch, RRF fusion, document pre-filter
- [ ] 10. Post-retrieval: dedup, rerank, relevance threshold, compression, relevance gate
- [ ] 11. Generation: numbered-source prompt, `[n]` citations, token-budgeted memory
- [ ] 12. Output guardrails: citation check + batched grounding judge
- [ ] 13. Chat API: SSE stream, verdict event, inspector payload, turn persistence with citation snapshots
- [ ] 14. UI chat: sidebar (upload, documents, selector) + streamed chat with clickable citations
- [ ] 15. UI inspector: per-answer pipeline inspector
- [ ] 16. Langfuse: compose services, trace export, PII-redacted telemetry, cost estimates
- [ ] 17. Golden set: sample PDF + reviewed synthetic Q&A with page/span evidence
- [ ] 18. Offline eval: retrieval metrics + Ragas, JSON/Markdown report, scores to Langfuse
- [ ] 19. Eval API + UI evaluation page
- [ ] 20. End-to-end smoke test + README (architecture diagram, setup, screenshots)
- [ ] 21. CI: GitHub Actions running the pre-push gate (`make check`) + image build
