"""How the Ollama client fails: the server unreachable, or the request rejected."""

import httpx
import ollama

# The client converts only HTTP status and connect errors; other transport failures
# (a dropped connection mid-request, a timeout) reach us as raw httpx errors.
UNREACHABLE_ERRORS = (ConnectionError, httpx.TransportError)
REJECTED_ERRORS = (ollama.ResponseError, ollama.RequestError)
