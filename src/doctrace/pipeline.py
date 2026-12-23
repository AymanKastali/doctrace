"""The whole RAG pipeline: ingest a PDF, answer a question. Every step lands in a `Trace`."""

from dataclasses import dataclass, field
from hashlib import sha256
from typing import TYPE_CHECKING

import ollama
from pydantic import ValidationError
from qdrant_client import QdrantClient

from doctrace.llm import LanguageModel
from doctrace.pipeline_trace import Trace
from doctrace.steps.chunk import chunk_document, create_chunker
from doctrace.steps.embed import Embedder
from doctrace.steps.generate import generate_answer
from doctrace.steps.guard_input import check_injection, create_injection_classifier
from doctrace.steps.index import ChunkIndex
from doctrace.steps.parse import create_pdf_converter, parse_pdf
from doctrace.steps.rerank import Reranker, rerank
from doctrace.steps.retrieve import retrieve
from doctrace.steps.rewrite import RewrittenQuery, Turn, rewrite_query
from doctrace.steps.verify import check_citations, judge_grounding

if TYPE_CHECKING:
    from docling.document_converter import DocumentConverter
    from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
    from transformers import TextClassificationPipeline

    from doctrace.chunks import ScoredChunk
    from doctrace.settings import Settings
    from doctrace.steps.verify import GroundingVerdict

BLOCKED_REPLY = "This question looks like a prompt-injection attempt, so it was not answered."
NOT_FOUND_REPLY = "I could not find anything relevant to that in the documents."
INVALID_CITATIONS_REPLY = "My answer cited sources that do not exist, so none is shown."


@dataclass(frozen=True)
class Answer:
    text: str
    trace: Trace
    sources: list[ScoredChunk] = field(default_factory=list)  # [n] in `text` is sources[n - 1]
    grounding: GroundingVerdict | None = None  # None when not judged, or the reply was unreadable

    @property
    def is_unchecked(self) -> bool:
        """Sources are attached only once the judge has run, so None here means unreadable."""
        return bool(self.sources) and self.grounding is None

    @property
    def is_ungrounded(self) -> bool:
        return self.grounding is not None and not self.grounding.is_grounded


@dataclass(frozen=True)
class RagPipeline:
    pdf_converter: DocumentConverter
    chunker: HybridChunker
    embedder: Embedder
    index: ChunkIndex
    injection_classifier: TextClassificationPipeline
    reranker: Reranker
    llm: LanguageModel

    @classmethod
    def from_settings(cls, settings: Settings) -> RagPipeline:
        """Loads every local model; slow, so build one pipeline per process."""
        ollama_client = ollama.Client(host=str(settings.ollama_url))
        return cls(
            pdf_converter=create_pdf_converter(settings.docling_models_dir),
            chunker=create_chunker(settings.tokenizer_dir),
            embedder=Embedder(ollama_client, settings.embedding_model),
            index=ChunkIndex(
                QdrantClient(url=str(settings.qdrant_url)), settings.qdrant_collection
            ),
            injection_classifier=create_injection_classifier(settings.injection_classifier_dir),
            reranker=Reranker(settings.reranker_dir),
            llm=LanguageModel(ollama_client, settings.llm_model),
        )

    def has_documents(self) -> bool:
        return self.index.has_documents()

    def is_indexed(self, pdf: bytes, filename: str) -> bool:
        return self.index.contains_document(filename, _content_hash(pdf))

    def ingest(self, pdf: bytes, filename: str) -> Trace:
        trace = Trace()
        with trace.step("Parse (Docling, no OCR)") as output:
            document = parse_pdf(self.pdf_converter, pdf, filename)
            output["pages"] = document.num_pages()
            output["text_items"] = len(document.texts)
        with trace.step("Chunk (structure-aware, token-sized)") as output:
            chunks = chunk_document(self.chunker, document, filename)
            output["chunk_count"] = len(chunks)
            output["chunks"] = chunks
        with trace.step("Embed (dense vectors)") as output:
            vectors = self.embedder.embed_passages([chunk.text for chunk in chunks])
            output["vector_count"] = len(vectors)
            output["dimensions"] = len(vectors[0]) if vectors else 0
        with trace.step("Index (Qdrant: dense + BM25)") as output:
            self.index.replace_document(filename, _content_hash(pdf), chunks, vectors)
            output["indexed_chunks"] = len(chunks)
        return trace

    def ask(self, question: str, history: list[Turn]) -> Answer:
        trace = Trace()
        with trace.step("Input guardrail (prompt injection)") as output:
            verdict = check_injection(self.injection_classifier, question)
            output["verdict"] = verdict
        if verdict.is_blocked:
            return Answer(BLOCKED_REPLY, trace)
        with trace.step("Query rewrite (history-aware + expansions)") as output:
            try:
                rewritten = rewrite_query(self.llm, question, history)
            except ValidationError as error:
                rewritten = RewrittenQuery.unchanged(question)
                output["fallback_reason"] = str(error)
            output["rewrite"] = rewritten
            output["search_queries"] = rewritten.search_queries
        sources = self._find_sources(trace, rewritten)
        if not sources:
            return Answer(NOT_FOUND_REPLY, trace)
        return self._answer_from(trace, rewritten.standalone_question, sources)

    def _find_sources(self, trace: Trace, rewritten: RewrittenQuery) -> list[ScoredChunk]:
        with trace.step("Hybrid retrieval (dense + BM25, RRF fusion)") as output:
            candidates = retrieve(self.index, self.embedder, rewritten.search_queries)
            output["candidates"] = candidates
        with trace.step("Rerank (cross-encoder, relevance gate)") as output:
            sources = rerank(self.reranker, rewritten.standalone_question, candidates)
            output["kept"] = sources
        return sources

    def _answer_from(self, trace: Trace, question: str, sources: list[ScoredChunk]) -> Answer:
        with trace.step("Generate (numbered sources, [n] citations)") as output:
            generation = generate_answer(self.llm, question, sources)
            output["generation"] = generation
        with trace.step("Citation check") as output:
            citations = check_citations(generation.answer, len(sources))
            output["citations"] = citations
        is_uncited = not citations.cited
        if is_uncited:  # the model's own "not in the documents" reply cites nothing
            return Answer(NOT_FOUND_REPLY, trace)
        if citations.invalid:
            return Answer(INVALID_CITATIONS_REPLY, trace)
        with trace.step("Grounding judge") as output:
            try:
                grounding = judge_grounding(self.llm, generation.answer, sources)
            except ValidationError as error:
                grounding = None
                output["fallback_reason"] = str(error)
            output["grounding"] = grounding
        return Answer(generation.answer, trace, sources, grounding)


def _content_hash(pdf: bytes) -> str:
    return sha256(pdf).hexdigest()
