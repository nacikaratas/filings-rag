from __future__ import annotations

from pathlib import Path

from filings_rag.domain.documents import Box, FilingMeta, Line, Page, ParsedDocument, TableBlock
from filings_rag.domain.retrieval import Hit

CORPUS = Path(__file__).resolve().parents[2] / "data" / "filings"
EVAL_FILE = Path(__file__).resolve().parents[2] / "eval" / "questions.jsonl"

BODY = 11.0
HEADING = 14.0
PAGE_H = 842.0


class PageWriter:
    """Lays out synthetic lines top to bottom, the way a PDF parser would report them."""

    def __init__(self, number: int) -> None:
        self.number = number
        self.top = 60.0
        self.blocks: list[Line | TableBlock] = []

    def line(self, text: str, size: float = BODY, gap: float = 5.0) -> PageWriter:
        self.blocks.append(Line(text, Box(self.number, 56.0, self.top, 540.0, self.top + size), size))
        self.top += size + gap
        return self

    def paragraph_break(self) -> PageWriter:
        self.top += 12.0
        return self

    def heading(self, text: str) -> PageWriter:
        self.paragraph_break()
        return self.line(text, HEADING, 8.0)

    def table(self, rows: list[list[str]]) -> PageWriter:
        height = 16.0 * len(rows)
        self.blocks.append(
            TableBlock(tuple(tuple(r) for r in rows), Box(self.number, 56.0, self.top, 400.0, self.top + height))
        )
        self.top += height + 10
        return self

    def furniture(self, header: str, footer: str) -> PageWriter:
        self.blocks.insert(0, Line(header, Box(self.number, 56.0, 30.0, 300.0, 38.0), 8.0))
        self.blocks.append(Line(footer, Box(self.number, 480.0, 815.0, 540.0, 823.0), 8.0))
        return self

    def page(self) -> Page:
        return Page(self.number, 595.0, PAGE_H, tuple(sorted(self.blocks, key=lambda b: b.box.top)))


def document(*pages: PageWriter) -> ParsedDocument:
    return ParsedDocument(tuple(p.page() for p in pages))


META = FilingMeta("Acme Holding A.Ş.", "2025 Faaliyet Raporu", 2025, "annual_report", "turkish")
META_EN = FilingMeta("Acme Payments Ltd", "Annual Report 2025", 2025, "annual_report", "english")


def hit(
    chunk_id: int,
    content: str,
    *,
    section: str = "Financial Review",
    company: str = "Acme Payments Ltd",
    year: int = 2025,
    kind: str = "text",
    document_id: int = 1,
    rrf: float = 0.03,
) -> Hit:
    return Hit(
        chunk_id=chunk_id,
        document_id=document_id,
        company=company,
        title=f"Annual Report {year}",
        fiscal_year=year,
        section=section,
        kind=kind,
        content=content,
        page_start=1,
        page_end=1,
        rrf_score=rrf,
    )
