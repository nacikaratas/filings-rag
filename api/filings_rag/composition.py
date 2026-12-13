"""Composition root: the only place that picks concrete adapters."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from filings_rag.application.ask import AskQuestion, SearchFilings
from filings_rag.application.evaluate import RunEvaluation
from filings_rag.application.ingest import IngestFiling, IngestResult
from filings_rag.application.ports import AnswerWriter, Embedder
from filings_rag.config import Settings
from filings_rag.domain.chunking import Chunker
from filings_rag.domain.documents import FilingMeta
from filings_rag.domain.grounding import ExtractiveWriter
from filings_rag.domain.retrieval import LexicalReranker
from filings_rag.infrastructure.embedders import HashingEmbedder, OpenAICompatibleEmbedder
from filings_rag.infrastructure.llm import OpenAICompatibleWriter
from filings_rag.infrastructure.pdf_parser import PdfPlumberParser
from filings_rag.infrastructure.pg import PgRepository
from filings_rag.infrastructure.render import PageRenderer

log = logging.getLogger(__name__)


@dataclass
class Container:
    settings: Settings
    repo: PgRepository
    embedder: Embedder
    writer: AnswerWriter
    ingest: IngestFiling
    search: SearchFilings
    ask: AskQuestion
    evaluation: RunEvaluation
    renderer: PageRenderer


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "openai":
        return OpenAICompatibleEmbedder(settings.llm_base_url, settings.llm_api_key, settings.embedding_model)
    return HashingEmbedder()


def build_writer(settings: Settings) -> AnswerWriter:
    if settings.answer_writer == "openai":
        return OpenAICompatibleWriter(settings.llm_base_url, settings.llm_api_key, settings.llm_model)
    return ExtractiveWriter()


def build(settings: Settings, repo: PgRepository | None = None) -> Container:
    repo = repo or PgRepository(settings.database_url)
    embedder = build_embedder(settings)
    writer = build_writer(settings)
    reranker = LexicalReranker()
    search = SearchFilings(embedder, repo, settings.hnsw_ef_search)
    ask = AskQuestion(search, reranker, writer, repo)
    return Container(
        settings=settings,
        repo=repo,
        embedder=embedder,
        writer=writer,
        ingest=IngestFiling(PdfPlumberParser(), Chunker(), embedder, repo),
        search=search,
        ask=ask,
        evaluation=RunEvaluation(search, reranker, ask, repo),
        renderer=PageRenderer(),
    )


def ingest_corpus(container: Container, directory: Path) -> list[IngestResult]:
    """Ingest every filing listed in <directory>/manifest.json (idempotent: known files are skipped by hash)."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    results = []
    for entry in manifest:
        meta = FilingMeta(
            company=entry["company"],
            title=entry["title"],
            fiscal_year=int(entry["fiscal_year"]),
            doc_type=entry["doc_type"],
            language=entry["language"],
        )
        result = container.ingest.execute((directory / entry["file"]).read_bytes(), meta, entry.get("slug"))
        log.info(
            "%s: %s (%d pages, %d chunks)",
            "ingested" if result.created else "known",
            result.slug,
            result.pages,
            result.chunks,
        )
        results.append(result)
    return results
