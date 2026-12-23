# doctrace

Upload a text-based PDF and chat with it. A portfolio piece showcasing every step of a modern
RAG pipeline in the least code that does it. **Pipeline visibility is the top priority**;
a clean chat UI comes second.

- Design: `docs/DESIGN.md`
- Stack and the reasons behind each choice: `docs/STACK.md` (authoritative; don't swap tools without updating it)

## Hard rules

- **Bare minimum, every RAG step, best practice.** Keep the code as small and simple as it
  can be while every modern RAG step still runs for real, the way current best practice does
  it. No layers, ports, options or infrastructure the pipeline doesn't need; when in doubt,
  leave it out.
- **Python only.** One Streamlit app (`src/doctrace/app.py`) runs the pipeline in-process.
- **Offline at runtime.** No network calls except to the local Ollama and Qdrant. Models are
  downloaded once by `make models`, never at request time. No cloud LLM APIs.
- **No RAG frameworks** (LangChain, LlamaIndex, Haystack). Steps are hand-rolled;
  focused libraries (Docling, qdrant-client, transformers) do the work inside them.
- **Every pipeline step is its own module** in `src/doctrace/steps/`, and its output and
  timing land in the `Trace` the UI shows under each answer.
- **Every answer cites `[n]` → chunk → filename + page.** No citation-free answers.
- **Look up library APIs with context7 before using them.** Pin exact versions.
- Out of scope: OCR, non-PDF formats, auth, multi-user, scaling, agents, an HTTP API.

## Commands

The `Makefile` is the entry point; run `make help` for every target.

```bash
make install                          # uv sync --locked + install git hooks
make format                           # ruff format + ruff check --fix
make check                            # everything the pre-push hook runs (lint, types, tests)
make test                             # unit tests (no services needed)
make models                           # download every model once (needs Ollama running)
make up                               # start Qdrant, waits until healthy
make run                              # make up, then the app on 127.0.0.1:8501 (needs Ollama running)
make down                             # stop Qdrant (its data is kept)
make logs                             # follow Qdrant's logs
```

## Task workflow (required, every task)

1. Each task gets its own branch, created fresh from an up-to-date `main`.
   **Make no commits while developing.**
2. When the task is done, dispatch the clean-code plugin's `clean-code:reviewer` agent on
   the changed production files and apply its fixes. Repeat until the verdict is `approve`, then make sure
   `make check` passes.
3. Present the finished work for the user to review locally. Wait for explicit approval.
4. Only after approval: commit in logical commits, push, and open the PR.
   **An open PR means ready to merge**, never a draft or work in progress.
5. Report the PR link, and never merge until told to.
6. After the PR is merged: switch to `main`, pull, then delete the task branch
   locally and on the remote. Only `main` remains between tasks.
7. Then tick the task's item in `docs/PROGRESS.md` (`- [ ]` → `- [x]`), commit it on
   `main` as `docs: mark task <n> done`, and push. Never tick an item before its PR is merged.

## Conventions

- Config only through pydantic-settings; every variable is documented in `.env.example`.
  The local `.env` (git-ignored, never committed) mirrors `.env.example` key for key:
  whenever a variable is added, renamed or removed in one, change the other in the same edit.
- Never `print`; the UI's trace is how the pipeline is observed.
- Git hooks (pre-commit framework) run lint, type-check, secret scan and tests
  before every push. Never bypass them (`--no-verify`); fix the failure instead.
- Model calls stay thin; the logic around them is pure functions with unit tests.
- Dependencies: `uv add` / `uv remove`, never hand-edit `uv.lock`.
- Docker runs Qdrant only: non-root user, healthcheck, pinned image, port on loopback only.
- Use the native Docker Engine (context `default`), which holds the Qdrant volume, never
  Docker Desktop. The Makefile pins it; for raw `docker` commands use `--context default`.
