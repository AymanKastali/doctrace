from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import httpx
import ollama
import pytest

from doctrace.engine.adapters.ollama.embedder import OllamaEmbedder
from doctrace.engine.documents import IndexingError, ServiceUnavailableError
from doctrace.engine.retrieval_errors import RetrievalError, RetrievalUnavailableError
from doctrace.engine.settings import IndexingSettings

SECRET_TEXT = "confidential chunk text"


@dataclass
class _EmbedResponse:
    embeddings: list[list[float]]


@dataclass
class _StubClient:
    """Stands in for `ollama.Client`: each input's vector is `[its length]`."""

    calls: list[dict[str, object]] = field(default_factory=list)

    def embed(self, *, model: str, input: Sequence[str], truncate: bool) -> _EmbedResponse:  # noqa: A002 - ollama's name
        self.calls.append({"model": model, "input": list(input), "truncate": truncate})
        return _EmbedResponse(embeddings=[[float(len(text))] for text in input])


@dataclass
class _FailingClient:
    error: Exception

    def embed(self, *, model: str, input: Sequence[str], truncate: bool) -> _EmbedResponse:  # noqa: A002, ARG002 - ollama's signature
        raise self.error


def test_batches_inputs_and_keeps_order() -> None:
    client = _StubClient()
    embedder = OllamaEmbedder(client, embedding_model="m", batch_size=2)  # ty: ignore[invalid-argument-type]

    vectors = embedder.embed_documents(["a", "bb", "ccc", "dddd", "eeeee"])

    assert vectors == [[1.0], [2.0], [3.0], [4.0], [5.0]]
    assert [call["input"] for call in client.calls] == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]
    assert {(call["model"], call["truncate"]) for call in client.calls} == {("m", False)}
    assert embedder.embedding_model == "m"


def test_empty_input_makes_no_call() -> None:
    client = _StubClient()
    embedder = OllamaEmbedder(client, embedding_model="m", batch_size=2)  # ty: ignore[invalid-argument-type]

    assert embedder.embed_documents([]) == []
    assert client.calls == []


@pytest.mark.parametrize(
    "error",
    [
        ollama.ResponseError("x"),
        ollama.RequestError("x"),
        ConnectionError(),
        httpx.ReadError("x"),
    ],
    ids=["response", "request", "connection", "transport"],
)
def test_ollama_errors_become_indexing_errors(error: Exception) -> None:
    embedder = OllamaEmbedder(_FailingClient(error), embedding_model="m", batch_size=2)  # ty: ignore[invalid-argument-type]

    with pytest.raises(IndexingError, match="embedding") as raised:
        embedder.embed_documents([SECRET_TEXT])

    assert SECRET_TEXT not in str(raised.value)
    assert raised.value.__cause__ is error


@pytest.fixture
def real_embedder() -> Iterator[tuple[OllamaEmbedder, IndexingSettings]]:
    settings = IndexingSettings()
    with ollama.Client(host=str(settings.ollama_url)) as client:
        yield OllamaEmbedder(client, settings.embedding_model, settings.embed_batch_size), settings


@pytest.mark.integration
def test_embeds_with_the_real_model(real_embedder: tuple[OllamaEmbedder, IndexingSettings]) -> None:
    embedder, settings = real_embedder

    vectors = embedder.embed_documents(["The cat sat on the mat.", "Revenue grew 4%."])

    assert [len(vector) for vector in vectors] == [settings.embedding_dimensions] * 2


@pytest.mark.integration
def test_input_over_context_raises_indexing_error(
    real_embedder: tuple[OllamaEmbedder, IndexingSettings],
) -> None:
    embedder, _ = real_embedder

    with pytest.raises(IndexingError):
        embedder.embed_documents(["word " * 40_000])


@dataclass
class _ShortClient:
    """Returns one vector fewer than it was given texts."""

    def embed(self, *, model: str, input: Sequence[str], truncate: bool) -> _EmbedResponse:  # noqa: A002, ARG002 - ollama's signature
        return _EmbedResponse(embeddings=[[1.0]] * (len(input) - 1))


def test_vector_count_mismatch_raises_indexing_error() -> None:
    embedder = OllamaEmbedder(_ShortClient(), embedding_model="m", batch_size=2)  # ty: ignore[invalid-argument-type]

    with pytest.raises(IndexingError, match="1 vectors for 2 texts"):
        embedder.embed_documents(["a", "b"])


@pytest.mark.parametrize(
    "error", [ConnectionError(), httpx.ConnectError("x")], ids=["connection", "transport"]
)
def test_ollama_connection_error_is_service_unavailable(error: Exception) -> None:
    embedder = OllamaEmbedder(_FailingClient(error), embedding_model="m", batch_size=2)  # ty: ignore[invalid-argument-type]

    with pytest.raises(ServiceUnavailableError, match="embedding"):
        embedder.embed_documents([SECRET_TEXT])


@pytest.mark.parametrize(
    "error", [ollama.ResponseError("x"), ollama.RequestError("x")], ids=["response", "request"]
)
def test_ollama_response_error_is_not_service_unavailable(error: Exception) -> None:
    embedder = OllamaEmbedder(_FailingClient(error), embedding_model="m", batch_size=2)  # ty: ignore[invalid-argument-type]

    with pytest.raises(IndexingError) as raised:
        embedder.embed_documents([SECRET_TEXT])

    assert not isinstance(raised.value, ServiceUnavailableError)


QUERY_INSTRUCTION = "Instruct: Given a question, retrieve passages from a document that answer it"


def test_embed_queries_prefixes_the_instruction_in_one_call() -> None:
    client = _StubClient()
    embedder = OllamaEmbedder(client, embedding_model="m", batch_size=1)  # ty: ignore[invalid-argument-type]

    vectors = embedder.embed_queries(["a", "bb"])

    prefixed = [f"{QUERY_INSTRUCTION}\nQuery: a", f"{QUERY_INSTRUCTION}\nQuery: bb"]
    assert client.calls == [{"model": "m", "input": prefixed, "truncate": False}]
    assert vectors == [[float(len(text))] for text in prefixed]


def test_embed_documents_get_no_instruction() -> None:
    client = _StubClient()
    embedder = OllamaEmbedder(client, embedding_model="m", batch_size=2)  # ty: ignore[invalid-argument-type]

    embedder.embed_documents(["a"])

    assert client.calls[0]["input"] == ["a"]


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ConnectionError(), RetrievalUnavailableError),
        (httpx.ReadTimeout("x"), RetrievalUnavailableError),
        (ollama.ResponseError(SECRET_TEXT), RetrievalError),
        (ollama.RequestError(SECRET_TEXT), RetrievalError),
    ],
    ids=["connection", "timeout", "response", "request"],
)
def test_embed_queries_errors_are_retrieval_errors(
    error: Exception, expected: type[RetrievalError]
) -> None:
    embedder = OllamaEmbedder(_FailingClient(error), embedding_model="m", batch_size=2)  # ty: ignore[invalid-argument-type]

    with pytest.raises(expected, match="embedding") as raised:
        embedder.embed_queries([SECRET_TEXT])

    assert type(raised.value) is expected
    assert SECRET_TEXT not in str(raised.value)
    assert raised.value.__cause__ is error


def test_embed_queries_vector_count_mismatch_is_a_retrieval_error() -> None:
    embedder = OllamaEmbedder(_ShortClient(), embedding_model="m", batch_size=2)  # ty: ignore[invalid-argument-type]

    with pytest.raises(RetrievalError, match="1 vectors for 2 texts"):
        embedder.embed_queries(["a", "b"])


@pytest.mark.integration
def test_embeds_queries_with_the_real_model(
    real_embedder: tuple[OllamaEmbedder, IndexingSettings],
) -> None:
    embedder, settings = real_embedder

    vectors = embedder.embed_queries(["What did the cat sit on?"])

    assert [len(vector) for vector in vectors] == [settings.embedding_dimensions]
