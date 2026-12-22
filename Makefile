.DEFAULT_GOAL := help
# The stack needs the native engine's NVIDIA runtime, which Docker Desktop's VM lacks.
export DOCKER_CONTEXT ?= default
.PHONY: help install format lint typecheck test check models run up up-cpu down logs

help: ## List every target
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-12s %s\n", $$1, $$2}'

install: ## Install dependencies from the lockfile and the git hooks
	uv sync --locked
	uv run pre-commit install

format: ## Format and auto-fix lint findings
	uv run ruff format .
	uv run ruff check --fix .

lint: ## Check formatting, lint rules and the compose files (no fixes)
	uv run ruff format --check .
	uv run ruff check .
	docker compose --env-file .env.example config --quiet

typecheck: ## Type-check the source and tests
	uv run ty check

test: ## Run the unit tests (no services needed)
	uv run pytest

check: lint typecheck test ## Everything the pre-push hook runs

models: ## Download the Docling models, tokenizer, injection classifier and reranker once
	uv run python -m doctrace.download_models

run: ## Run the app from source on http://127.0.0.1:8502 (needs Ollama and Qdrant: make up)
	uv run streamlit run src/doctrace/app.py --browser.gatherUsageStats false --server.address 127.0.0.1 --server.port 8502

up: ## Build and start the stack on the GPU; returns once every service is healthy
	docker compose up -d --build --wait

up-cpu: ## Same as up, for machines without the NVIDIA runtime
	docker compose -f compose.yaml -f compose.cpu.yaml up -d --build --wait

down: ## Stop the stack (volumes are kept)
	docker compose down

logs: ## Follow the logs of every service
	docker compose logs -f
