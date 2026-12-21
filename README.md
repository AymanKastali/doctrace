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

A [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/): one lockfile,
one package per deployable, each with its own `pyproject.toml`, `src/` layout and tests.

```
packages/
  core/   doctrace_core   shared settings, logging and tracing
  api/    doctrace_api    FastAPI service
  ui/     doctrace_ui     Streamlit app
```

The API and UI never import each other, and core imports neither; `make imports` enforces it.

## Getting started

Requirements: [uv](https://docs.astral.sh/uv/) 0.14.0. uv installs the Python version
pinned in `.python-version`.

```bash
make install    # install every package and dev tool from the lockfile, plus git hooks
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
