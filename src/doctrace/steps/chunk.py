"""Chunk: a Docling document → passages that follow its structure, sized for the embedding model.

Each chunk's text is prefixed with its section headings, so it stands alone for search.
"""

from typing import TYPE_CHECKING

from docling_core.transforms.chunker.doc_chunk import DocChunk
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer

from doctrace.chunks import Chunk

if TYPE_CHECKING:
    from pathlib import Path

    from docling_core.types.doc.document import DoclingDocument

MAX_CHUNK_TOKENS = 512
ERROR_EXCERPT_CHARS = 80


class ChunkWithoutPageError(ValueError):
    """Docling produced a chunk no page can be cited for."""


def create_chunker(tokenizer_dir: Path) -> HybridChunker:
    """Counts tokens with the embedding model's own tokenizer, loaded from disk."""
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    embedding_tokenizer = HuggingFaceTokenizer(tokenizer=tokenizer, max_tokens=MAX_CHUNK_TOKENS)
    return HybridChunker(tokenizer=embedding_tokenizer, merge_peers=True)


def chunk_document(chunker: HybridChunker, document: DoclingDocument, filename: str) -> list[Chunk]:
    # HybridChunker yields DocChunks typed as their base class; validating returns the instance.
    doc_chunks = [DocChunk.model_validate(base_chunk) for base_chunk in chunker.chunk(document)]
    non_empty_chunks = [doc_chunk for doc_chunk in doc_chunks if doc_chunk.text.strip()]
    return [
        Chunk(
            filename=filename,
            page=_first_page(doc_chunk),
            position=chunk_position,
            text=chunker.contextualize(doc_chunk),
        )
        for chunk_position, doc_chunk in enumerate(non_empty_chunks)
    ]


def _first_page(doc_chunk: DocChunk) -> int:
    page_numbers = [prov.page_no for item in doc_chunk.meta.doc_items for prov in item.prov]
    if not page_numbers:
        excerpt = doc_chunk.text[:ERROR_EXCERPT_CHARS]
        message = f"no page for the chunk starting {excerpt!r}"
        raise ChunkWithoutPageError(message)
    return min(page_numbers)
