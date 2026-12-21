#!/usr/bin/env bash
# Reads the API key from its secret file at start, so it never appears in `docker inspect`,
# then hands over to the image's own entrypoint.
set -euo pipefail

QDRANT__SERVICE__API_KEY="$(< /run/secrets/doctrace_qdrant_api_key)"
export QDRANT__SERVICE__API_KEY
exec /qdrant/entrypoint.sh "$@"
