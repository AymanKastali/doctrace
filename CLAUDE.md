# doctrace

Upload a text-based PDF and chat with it. A portfolio piece showcasing a modern,
end-to-end RAG pipeline. **Pipeline visibility is the top priority**; a clean
chat UI comes second.

- Design: `docs/DESIGN.md`
- Stack and the reasons behind each choice: `docs/STACK.md` (authoritative; don't swap tools without updating it)

## Hard rules

- **Best practices, always.** Every task and every decision follows current best
  practice for the tool or domain involved; when cutting a corner is tempting, don't.
- **Python only.** FastAPI (`api`), Streamlit (`ui`).
- **Offline at runtime.** No network calls except to compose services. Models are
  pulled once by the init step, never at request time. No cloud LLM APIs.
- **No RAG frameworks** (LangChain, LlamaIndex, Haystack). Stages are hand-rolled;
  focused libraries (Docling, Presidio, Ragas, qdrant-client) do the work inside them.
- **Every pipeline stage is its own module** with typed (Pydantic) input and output,
  one OpenTelemetry span, and unit tests. Its output must be inspectable in the UI.
- **Every answer cites `[n]` → chunk → filename + page.** No citation-free answers.
- **Look up library APIs with context7 before using them.** Pin exact versions.
- Out of scope: OCR, non-PDF formats, auth, multi-user, scaling, agents.

## Commands

The `Makefile` is the entry point; run `make help` for every target.

```bash
make install                          # uv sync --locked + install git hooks
make format                           # ruff format + ruff check --fix
make check                            # everything the pre-push hook runs
make imports                          # architecture contracts (import-linter)
make test                             # unit tests (no services needed)
make test-integration                 # needs `make up` and `make models`
make models                           # download Docling models, embedding tokenizer + injection classifier once (offline afterwards)
make run-api                          # API on 127.0.0.1:8000 (reload)
make run-ui                           # Streamlit on 127.0.0.1:8501
make up                               # build + start the full stack (GPU), waits until healthy
make up-cpu                           # same, without the NVIDIA runtime
make down                             # stop the stack (volumes kept)
make logs                             # follow every service's logs
make migrate                          # upgrade the app database to head (compose runs it before the API)
make migration message="..."          # autogenerate a migration; read and fix it before it lands
docker compose run --rm api python -m doctrace.engine.eval        # offline eval
```

## Task workflow (required, every task)

1. Each task gets its own branch, created fresh from an up-to-date `main`.
   **Make no commits while developing.**
2. When the task is done, run `/clean-code:review <changed files> --fix` on the
   uncommitted changes. Repeat until the verdict is `approve`, then make sure
   `make check` passes.
3. Present the finished work for the user to review locally. Wait for explicit approval.
4. Only after approval: commit in logical commits, push, and open the PR.
   **An open PR means ready to merge**, never a draft or work in progress.
5. Once CI exists (last task), wait for it; report the PR link and status, and never merge until told to.
6. After the PR is merged: switch to `main`, pull, then delete the task branch
   locally and on the remote. Only `main` remains between tasks.
7. Then tick the task's item in `docs/PROGRESS.md` (`- [ ]` → `- [x]`), commit it on
   `main` as `docs: mark task <n> done`, and push. Never tick an item before its PR is merged.

## Conventions

- Config only through pydantic-settings; every variable is documented in `.env.example`.
  The local `.env` (git-ignored, never committed) mirrors `.env.example` key for key:
  whenever a variable is added, renamed or removed in one, change the other in the same edit.
- Logging only through structlog (`structlog.get_logger(__name__)`): JSON in containers,
  rich console output locally. Never `print`, never configure `logging` elsewhere.
- Git hooks (pre-commit framework) run lint, type-check, security scans and tests
  before every push. Never bypass them (`--no-verify`); fix the failure instead.
- CI (GitHub Actions) is the project's last task; until then the hooks are the gate.
- LLM, embedding and reranker calls sit behind small interfaces so unit tests use fakes.
- Integration tests are marked `@pytest.mark.integration`.
- Dependencies: `uv add` / `uv remove`, never hand-edit `uv.lock`.
- Docker: multi-stage builds, non-root users, healthchecks, pinned image tags,
  internal services (Ollama, Qdrant, Postgres) never publish ports beyond what local dev needs.
- Docker runs on the native Docker Engine (context `default`, with the NVIDIA runtime), never
  Docker Desktop: its VM has no GPU and too little memory. The Makefile pins it; for raw
  `docker` commands use `--context default`.
