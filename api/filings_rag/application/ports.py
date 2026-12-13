"""Ports: what the use cases need from the outside world. Adapters live in infrastructure/."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from filings_rag.domain.documents import ChunkDraft, FilingMeta, ParsedDocument
from filings_rag.domain.grounding import Passage
from filings_rag.domain.retrieval import Hit, SearchFilters, SearchMode
from filings_rag.domain.text import Language


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class Reranker(Protocol):
    name: str

    def rerank(self, question: str, hits: list[Hit]) -> list[Hit]: ...


class AnswerWriter(Protocol):
    name: str

    def write(self, question: str, passages: list[Passage], language: Language | None = None) -> str: ...


class DocumentParser(Protocol):
    def parse(self, data: bytes) -> ParsedDocument: ...


@dataclass(frozen=True)
class StoredDocument:
    id: int
    slug: str
    company: str
    title: str
    fiscal_year: int
    doc_type: str
    language: str
    page_count: int
    chunk_count: int
    table_count: int
    sha256: str
    embedding_model: str
    ingested_at: str


@dataclass(frozen=True)
class NewFiling:
    slug: str
    meta: FilingMeta
    sha256: str
    data: bytes
    document: ParsedDocument
    chunks: list[ChunkDraft]
    embeddings: list[list[float]]
    embedding_model: str


@dataclass(frozen=True)
class SearchRequest:
    mode: SearchMode
    text: str
    vector: list[float] | None
    filters: SearchFilters = field(default_factory=SearchFilters)
    limit: int = 10
    candidates: int = 40  # depth of each arm before fusion
    ef_search: int = 80


class FilingRepository(Protocol):
    def find_by_sha(self, sha256: str) -> StoredDocument | None: ...

    def save_filing(self, filing: NewFiling) -> tuple[int, bool]:
        """Returns (document id, created). Same bytes ingested concurrently: one insert wins, the other gets False."""
        ...

    def corpus_embedding_models(self) -> list[str]: ...

    def search(self, request: SearchRequest) -> list[Hit]: ...

    def list_documents(self) -> list[StoredDocument]: ...

    def get_document(self, document_id: int) -> StoredDocument: ...

    def document_pdf(self, document_id: int) -> bytes: ...

    def page_view(self, document_id: int, page: int) -> dict[str, Any]: ...

    def document_tables(self, document_id: int) -> list[dict[str, Any]]: ...

    def save_answer(self, record: dict[str, Any]) -> int: ...

    def recent_answers(self, limit: int) -> list[dict[str, Any]]: ...

    def save_eval_run(self, config: dict[str, Any], summary: dict[str, Any], items: list[dict[str, Any]]) -> int: ...

    def latest_eval_run(self) -> dict[str, Any] | None: ...

    def stats(self) -> dict[str, Any]: ...
