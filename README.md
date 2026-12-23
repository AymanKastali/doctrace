<div align="center">

# doctrace

**Chat with a PDF, and see exactly how every answer was made.**

A modern RAG pipeline with nothing hidden: every answer cites its pages, and every step
shows what it produced and how long it took. It all runs on your own machine.

![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Ollama](https://img.shields.io/badge/Models-Ollama-000000?logo=ollama&logoColor=white)
![Qdrant](https://img.shields.io/badge/Search-Qdrant-DC244C?logo=qdrant&logoColor=white)
[![MIT license](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)

<img src="docs/images/answer.png" width="840" alt="The doctrace app: a question about a drop in production, answered in two sentences that each cite source 1, listed below as sample.pdf, page 2">

</div>

## Why doctrace

Most RAG demos are a black box: a question goes in, an answer comes out, and you have to trust
it. doctrace opens the box.

- **🔍 Every step is visible.** Open the trace under any answer to see the rewritten question,
  the chunks found, their scores, the exact prompt and the time each step took.
- **📌 Every answer is cited.** Each `[n]` leads to a filename, a page and the passage
  itself. An answer that cites a source that doesn't exist is never shown.
- **🛑 It can say no.** Prompt injections are refused, and when nothing relevant is found it says
  so instead of guessing.
- **🔒 It stays on your machine.** Once the models are downloaded, no cloud API is called and
  your documents never leave your computer.
- **🧩 No RAG framework.** Each step is one short Python module you can read in a few minutes.

## How it works

<div align="center">

<img src="docs/images/pipeline.svg" width="840" alt="The doctrace pipeline. Once per PDF: parse, chunk, embed and store in Qdrant. For every question: input guardrail, rewrite and expand, hybrid retrieval from Qdrant, rerank, generate, verify, cited answer. It stops early on a prompt injection, when nothing is relevant, or when no citation is valid.">

</div>

| Step                 | What it does                                                                | Code                                                                                  |
| -------------------- | --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| **Parse**            | Reads text, headings, tables and page numbers with Docling                  | [`parse.py`](src/doctrace/steps/parse.py)                                             |
| **Chunk**            | Splits along the document's structure, up to 512 tokens a chunk             | [`chunk.py`](src/doctrace/steps/chunk.py)                                             |
| **Embed + index**    | Stores each chunk for search by meaning (vectors) and by exact words (BM25) | [`embed.py`](src/doctrace/steps/embed.py) · [`index.py`](src/doctrace/steps/index.py) |
| **Input guardrail**  | Refuses prompt injections, using a small local classifier                   | [`guard_input.py`](src/doctrace/steps/guard_input.py)                                 |
| **Rewrite + expand** | Turns a follow-up into a standalone question and adds up to 3 phrasings     | [`rewrite.py`](src/doctrace/steps/rewrite.py)                                         |
| **Hybrid retrieval** | Runs both searches for every phrasing and merges them into one top 20       | [`retrieve.py`](src/doctrace/steps/retrieve.py)                                       |
| **Rerank**           | Rescores the 20 with a cross-encoder and keeps at most 5 relevant ones      | [`rerank.py`](src/doctrace/steps/rerank.py)                                           |
| **Generate**         | Answers from those sources only, citing them as `[n]`                       | [`generate.py`](src/doctrace/steps/generate.py)                                       |
| **Verify**           | Checks that every citation is real, then has an LLM judge check every claim | [`verify.py`](src/doctrace/steps/verify.py)                                           |

[`pipeline.py`](src/doctrace/pipeline.py) wires the steps together.

## Inside a trace

The same question took about 8 seconds on a laptop, and the trace shows where they went: half
of it was the reranker, which left one source out of 20, scored 0.998.

<div align="center">

<img src="docs/images/trace.png" width="640" alt="An open pipeline trace listing seven steps with their timings, from the input guardrail at 90 ms to the grounding judge at 565 ms. The rerank step is expanded and shows one kept source with a score of 0.998">

</div>

## Run it

### Requirements

- [Docker](https://docs.docker.com/engine/install/), for Qdrant
- [uv](https://docs.astral.sh/uv/) 0.14.0
- [Ollama](https://ollama.com/download), running

### Start the app

```bash
cp .env.example .env
make install   # dependencies + git hooks
make models    # download every model once (several GB, so give it time)
make run       # start Qdrant and the app
```

Then:

1. Open <http://127.0.0.1:8501>.
2. Upload a PDF and press **Index it**.
3. Ask away.

> [!NOTE]
> The PDF needs real text: scanned pages are not supported.

It was built on a laptop with an 8 GB NVIDIA GPU, which runs the chat and embedding models; the
other models run on the CPU.

## Go deeper

- [Design](docs/DESIGN.md): goals, non-goals and each step in detail
- [Stack](docs/STACK.md): every tool and the reason it was chosen

`make check` runs the linter, type checker and tests. `make help` lists everything else.

## License

[MIT](LICENSE)
