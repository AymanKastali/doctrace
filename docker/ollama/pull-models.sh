#!/bin/sh
# Pulls each configured Ollama model once. `ollama pull` always contacts the registry,
# so a model that is already present is skipped: later starts stay offline.
set -eu

for model in "$DOCTRACE_LLM_MODEL" "$DOCTRACE_EMBEDDING_MODEL"; do
    if ollama show "$model" >/dev/null 2>&1; then
        echo "$model present, skipping"
        continue
    fi
    echo "pulling $model"
    if ! ollama pull "$model"; then
        echo "failed to pull $model" >&2
        exit 1
    fi
done
