"""Loads the embedding model's tokenizer from disk, so chunks are sized as the embedder counts."""

from typing import TYPE_CHECKING

from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer

from doctrace_engine.adapters.docling.model_files import require_downloaded

if TYPE_CHECKING:
    from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer

    from doctrace_engine.settings import EngineSettings


def load_embedding_tokenizer(settings: EngineSettings) -> BaseTokenizer:
    require_downloaded(settings.tokenizer_dir)
    tokenizer = AutoTokenizer.from_pretrained(settings.tokenizer_dir, local_files_only=True)
    return HuggingFaceTokenizer(tokenizer=tokenizer, max_tokens=settings.chunk_max_tokens)
