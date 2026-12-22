"""Rerank: score each candidate against the question with a cross-encoder, keep the best few.

A cross-encoder reads the question and the chunk together, so it judges relevance far better than
the hybrid retrieval scores; it is too slow to run on the whole document, hence after.
"""

from typing import TYPE_CHECKING

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from doctrace.chunks import ScoredChunk

if TYPE_CHECKING:
    from pathlib import Path

MAX_PAIR_TOKENS = 512
TOP_K = 5
# Relevance probability below which a chunk is dropped. With none left, the model is not asked.
MIN_RELEVANCE = 0.1


class Reranker:
    """bge-reranker-v2-m3 on CPU, loaded once from disk."""

    def __init__(self, model_dir: Path) -> None:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        if tokenizer is None:
            message = f"no tokenizer in {model_dir}: run `make models`"
            raise FileNotFoundError(message)
        self._tokenizer = tokenizer
        self._model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True
        ).eval()

    def relevance(self, question: str, passages: list[str]) -> list[float]:
        """One probability (0-1) per passage that it answers the question."""
        pairs = [[question, passage] for passage in passages]
        inputs = self._tokenizer(
            pairs, padding=True, truncation=True, max_length=MAX_PAIR_TOKENS, return_tensors="pt"
        )
        with torch.inference_mode():
            logits = self._model(**inputs).logits.view(-1).float()
        return logits.sigmoid().tolist()


def rerank(reranker: Reranker, question: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
    if not candidates:
        return []
    passages = [candidate.chunk.text for candidate in candidates]
    relevance_scores = reranker.relevance(question, passages)
    return select_most_relevant(candidates, relevance_scores)


def select_most_relevant(
    candidates: list[ScoredChunk], relevance_scores: list[float]
) -> list[ScoredChunk]:
    """The TOP_K candidates at or above MIN_RELEVANCE, best first, scored by relevance."""
    rescored = [
        ScoredChunk(chunk=candidate.chunk, score=score)
        for candidate, score in zip(candidates, relevance_scores, strict=True)
    ]
    relevant = [candidate for candidate in rescored if candidate.score >= MIN_RELEVANCE]
    best_first = sorted(relevant, key=lambda candidate: candidate.score, reverse=True)
    return best_first[:TOP_K]
