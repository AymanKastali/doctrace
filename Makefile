.DEFAULT_GOAL := help
# The stack needs the native engine's NVIDIA runtime, which Docker Desktop's VM lacks.
export DOCKER_CONTEXT ?= default
.PHONY: help install format lint typecheck imports test test-integration models audit secrets check run-api run-ui migrate migration up up-cpu down logs

help: ## List every target
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-18s %s\n", $$1, $$2}'

install: ## Install every extra and dev tool from the lockfile
	uv sync --locked
	uv run pre-commit install

format: ## Format and auto-fix lint findings
	uv run ruff format .
	uv run ruff check --fix .

lint: ## Check formatting, lint rules, Dockerfiles, shell scripts and compose files (no fixes)
	uv run ruff format --check .
	uv run ruff check .
	uv run hadolint Dockerfile
	uv run shellcheck docker/*/*.sh
	docker compose --env-file .env.example config --quiet
	docker compose --env-file .env.example -f compose.yaml -f compose.cpu.yaml config --quiet

typecheck: ## Type-check the source and tests
	uv run ty check

imports: ## Check the architecture contracts (import-linter)
	uv run lint-imports

test: ## Run unit tests with coverage
	uv run pytest --cov

# The CPU-only Torch builds carry a `+cpu` local tag PyPI doesn't know; audit them as the release they build.
# en-core-web-sm is skipped: a URL wheel, not on PyPI, so no advisory database covers it (its hash
# is pinned in uv.lock).
audit: ## Scan locked dependencies for known vulnerabilities
	@tmp=$$(mktemp) && trap 'rm -f "$$tmp"' EXIT && \
	uv export --frozen --all-extras --all-groups --no-emit-project --no-emit-package en-core-web-sm --format requirements.txt -o "$$tmp" --quiet && \
	sed -i -E 's/^(torch(vision)?==[0-9.]+)\+cpu/\1/' "$$tmp" && \
	uv run pip-audit --strict --disable-pip --require-hashes -r "$$tmp"

secrets: ## Scan the whole git history for secrets (gitleaks)
	uv run pre-commit run gitleaks-history --hook-stage manual

check: lint typecheck imports test audit secrets ## Everything the pre-push hook runs (no fixers)

test-integration: ## Run integration and model tests (needs make up and make models)
	uv run pytest -m "integration or models"

models: ## Download Docling models, the embedding tokenizer and the injection classifier once
	uv run python -m doctrace.engine.model_download

run-api: ## Run the API locally with auto-reload on http://127.0.0.1:8000
	uv run uvicorn doctrace.api.app:create_app --factory --reload --host 127.0.0.1 --port 8000

run-ui: ## Run the Streamlit UI locally on http://127.0.0.1:8501 (usage stats off: offline rule)
	uv run streamlit run src/doctrace/ui/app.py --browser.gatherUsageStats false --server.headless true --server.address 127.0.0.1

migrate: ## Upgrade the app database to the newest migration (no-op at head)
	uv run python -m doctrace.api.persistence.migrate

migration: ## Autogenerate a migration from the models; review it before it lands (message="...")
	@test -n "$(message)" || { echo 'usage: make migration message="add turns verdict"' >&2; exit 1; }
	uv run alembic revision --autogenerate -m "$(message)"

up: ## Build and start the stack on the GPU; returns once every service is healthy
	docker compose up -d --build --wait

up-cpu: ## Same as up, for machines without the NVIDIA runtime
	docker compose -f compose.yaml -f compose.cpu.yaml up -d --build --wait

down: ## Stop the stack (volumes are kept)
	docker compose down

logs: ## Follow the logs of every service
	docker compose logs -f
