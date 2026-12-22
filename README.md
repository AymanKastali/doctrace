# doctrace

Upload a text-based PDF and chat with it. Every answer cites its pages (`[n]` → filename +
page), and every step of the RAG pipeline is shown under the answer: what it produced and how
long it took.

A portfolio piece: a modern RAG pipeline built from small hand-written steps (no RAG
framework), running fully offline on a laptop GPU.

## The pipeline

```
PDF ─▶ parse ─▶ chunk ─▶ embed ─▶ index (Qdrant: dense + BM25)

question ─▶ injection guard ─▶ rewrite + expand ─▶ hybrid retrieval (RRF)
         ─▶ rerank + relevance gate ─▶ generate with [n] ─▶ citation + grounding check
```

One module per step in [`src/doctrace/steps/`](src/doctrace/steps), wired together in
[`pipeline.py`](src/doctrace/pipeline.py). Details: [design](docs/DESIGN.md) ·
[stack](docs/STACK.md).

## Run it

Needs Docker with the NVIDIA runtime (or `make up-cpu`, slower).

```bash
cp .env.example .env
make up        # builds, downloads every model once, starts on http://127.0.0.1:8501
```

## Develop

Needs [uv](https://docs.astral.sh/uv/) 0.14.0.

```bash
make install   # dependencies + git hooks
make models    # download the local models once
make up        # Ollama and Qdrant (and the app container)
make run       # the app from source on http://127.0.0.1:8502
make check     # lint, types, tests
```

## License

[MIT](LICENSE)
