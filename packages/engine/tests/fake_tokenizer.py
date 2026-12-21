"""Word-count tokenizers for chunking tests: one whitespace-separated word is one token."""

from collections.abc import Callable

from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer


class FakeTokenizer(BaseTokenizer):
    max_tokens: int = 20

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def get_max_tokens(self) -> int:
        return self.max_tokens

    def get_tokenizer(self) -> Callable[[str], int]:
        """The token counter semchunk splits with."""
        return self.count_tokens


class NonSplittingTokenizer(FakeTokenizer):
    """Its splitter sees no tokens, so HybridChunker cannot get a chunk under the limit."""

    def get_tokenizer(self) -> Callable[[str], int]:
        return lambda _text: 0
