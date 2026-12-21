# doctrace

Upload a text-based PDF and chat with it. Every answer cites its sources (`[n]` → filename
and page), and every stage of the RAG pipeline is traced and inspectable in the UI.

A portfolio piece: a modern, end-to-end RAG pipeline built from hand-rolled stages
(no RAG framework), running fully offline on a laptop GPU.

> **Status:** early development. The foundation (packaging, config, logging, tracing,
> quality gate) is in place; the pipeline arrives task by task. See
> [`docs/PROGRESS.md`](docs/PROGRESS.md).

## Documentation

- [Design](docs/DESIGN.md): goals, pipeline behaviour, decisions
- [Stack](docs/STACK.md): every tool and why it was chosen
- [Progress](docs/PROGRESS.md): build order, one task per pull request

## Project layout

One Python package, `doctrace`, in a [`src/` layout](https://packaging.python.org/discussions/src-layout-vs-flat-layout/);
`tests/` mirrors it.

```
src/doctrace/
  core/     shared settings, logging and tracing
  engine/   RAG pipeline: stages, ports and adapters
  api/      FastAPI service
  ui/       Streamlit app
tests/
  core/  engine/  api/  ui/
```

Core's dependencies are the base install; the engine, API and UI each add an extra
(`doctrace[engine]`, `doctrace[api]`, `doctrace[ui]`), so every image installs only its own;
locally, `make install` installs them all. The API and UI
never import each other, and core and the engine import neither; `make imports` enforces it.

## Getting started

Requirements: [uv](https://docs.astral.sh/uv/) 0.14.0. uv installs the Python version
pinned in `.python-version`.

```bash
make install    # install every extra and dev tool from the lockfile, plus git hooks
make check      # the full quality gate (lint, types, architecture, tests, security)
make run-api    # API on http://127.0.0.1:8000 (health check: /health)
make run-ui     # UI on http://127.0.0.1:8501
```

`make help` lists every target.

## Configuration

Settings come from environment variables or a `.env` file. Every variable is optional
and documented in [`.env.example`](.env.example):

```bash
cp .env.example .env
```

## License

[MIT](LICENSE)
