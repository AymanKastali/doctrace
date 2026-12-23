import pytest
from qdrant_client import QdrantClient

from doctrace.chunks import Chunk
from doctrace.steps.index import ChunkIndex

CHUNKS = [Chunk(filename="report.pdf", page=1, position=0, text="text")]
VECTORS = [[1.0, 0.0]]


@pytest.fixture
def client():
    return QdrantClient(":memory:")


@pytest.fixture
def index(client):
    return ChunkIndex(client, "chunks")


@pytest.mark.filterwarnings("ignore:Payload indexes have no effect")
def test_knows_which_version_of_a_file_is_indexed(index):
    assert not index.has_documents()
    assert not index.contains_document("report.pdf", "v1")

    index.replace_document("report.pdf", "v1", CHUNKS, VECTORS)

    assert index.has_documents()
    assert index.contains_document("report.pdf", "v1")
    assert not index.contains_document("report.pdf", "v2")
    assert not index.contains_document("other.pdf", "v1")

    index.replace_document("report.pdf", "v2", CHUNKS, VECTORS)

    assert index.contains_document("report.pdf", "v2")
    assert not index.contains_document("report.pdf", "v1")


@pytest.mark.filterwarnings("ignore:Payload indexes have no effect")
def test_a_document_whose_indexing_was_interrupted_can_be_indexed_again(index, client, monkeypatch):
    upload_points = client.upload_points

    def upload_then_fail(*args, **kwargs):
        upload_points(*args, **kwargs)
        raise ConnectionError

    monkeypatch.setattr(client, "upload_points", upload_then_fail)

    with pytest.raises(ConnectionError):
        index.replace_document("report.pdf", "v1", CHUNKS, VECTORS)

    assert not index.contains_document("report.pdf", "v1")
