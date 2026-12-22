import pytest

from doctrace.chunks import Chunk, ScoredChunk


@pytest.fixture
def make_source():
    def make(text: str = "text", page: int = 1, score: float = 0.5) -> ScoredChunk:
        chunk = Chunk(filename="report.pdf", page=page, position=page, text=text)
        return ScoredChunk(chunk=chunk, score=score)

    return make
