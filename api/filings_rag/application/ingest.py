from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from filings_rag.application.errors import InvalidDocument
from filings_rag.application.ports import DocumentParser, Embedder, FilingRepository, NewFiling
from filings_rag.domain.chunking import Chunker
from filings_rag.domain.documents import FilingMeta
from filings_rag.domain.text import fold

EMBED_BATCH = 64


@dataclass(frozen=True)
class IngestResult:
    document_id: int
    slug: str
    created: bool  # False when the exact same bytes were already ingested (idempotent re-upload)
    pages: int
    chunks: int
    tables: int


def slugify(text: str) -> str:
    table = str.maketrans("çğışöü", "cgisou")
    return re.sub(r"[^a-z0-9]+", "-", fold(text).translate(table)).strip("-")[:120]


class IngestFiling:
    def __init__(self, parser: DocumentParser, chunker: Chunker, embedder: Embedder, repo: FilingRepository) -> None:
        self.parser = parser
        self.chunker = chunker
        self.embedder = embedder
        self.repo = repo

    def execute(self, data: bytes, meta: FilingMeta, slug: str | None = None) -> IngestResult:
        if not data.startswith(b"%PDF"):
            raise InvalidDocument("expected a PDF file")
        digest = hashlib.sha256(data).hexdigest()
        existing = self.repo.find_by_sha(digest)
        if existing:
            return IngestResult(
                existing.id, existing.slug, False, existing.page_count, existing.chunk_count, existing.table_count
            )
        document = self.parser.parse(data)
        chunks = self.chunker.chunk(document, meta)
        if not chunks:
            raise InvalidDocument("no text could be extracted from the PDF")
        vectors: list[list[float]] = []
        for start in range(0, len(chunks), EMBED_BATCH):
            vectors += self.embedder.embed([c.search_text for c in chunks[start : start + EMBED_BATCH]])
        final_slug = slug or slugify(f"{meta.company}-{meta.fiscal_year}-{meta.title}")
        document_id, created = self.repo.save_filing(
            NewFiling(final_slug, meta, digest, data, document, chunks, vectors, self.embedder.name)
        )
        tables = sum(1 for c in chunks if c.kind == "table")
        return IngestResult(document_id, final_slug, created, len(document.pages), len(chunks), tables)
