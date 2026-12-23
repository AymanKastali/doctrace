.DEFAULT_GOAL := help
# The native engine holds the Qdrant volume; Docker Desktop would start with an empty one.
export DOCKER_CONTEXT ?= default
.PHONY: help install format lint typecheck test check models run up down logs

help: ## List every target
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-12s %s\n", $$1, $$2}'

install: ## Install dependencies from the lockfile and the git hooks
	uv sync --locked
	uv run pre-commit install

format: ## Format and auto-fix lint findings
	uv run ruff format .
	uv run ruff check --fix .

lint: ## Check formatting, lint rules and the compose file (no fixes)
	uv run ruff format --check .
	uv run ruff check .
	docker compose config --quiet

typecheck: ## Type-check the source and tests
	uv run ty check

test: ## Run the unit tests (no services needed)
	uv run pytest

check: lint typecheck test ## Everything the pre-push hook runs

models: ## Download every model once (needs Ollama running; several silent minutes)
	uv run python -m doctrace.download_models

# Offline at runtime: the app must never reach Hugging Face.
run: export HF_HUB_OFFLINE = 1
run: up ## Start Qdrant, then the app on http://127.0.0.1:8501 (needs Ollama running)
	uv run streamlit run src/doctrace/app.py

up: ## Start Qdrant; returns once it is healthy
	docker compose up -d --wait

down: ## Stop Qdrant (its data is kept)
	docker compose down

logs: ## Follow Qdrant's logs
	docker compose logs -f
