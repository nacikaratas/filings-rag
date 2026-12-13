"""What a parsed filing looks like, independent of the PDF library that produced it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from filings_rag.domain.text import Language

DocType = Literal["annual_report", "material_event", "other"]
ChunkKind = Literal["text", "table"]


@dataclass(frozen=True)
class Box:
    """A rectangle on a page in PDF points, origin top-left (pdfplumber's convention)."""

    page: int
    x0: float
    top: float
    x1: float
    bottom: float

    def union(self, other: Box) -> Box:
        assert self.page == other.page
        return Box(
            self.page,
            min(self.x0, other.x0),
            min(self.top, other.top),
            max(self.x1, other.x1),
            max(self.bottom, other.bottom),
        )


@dataclass(frozen=True)
class Line:
    text: str
    box: Box
    size: float  # dominant font size, used to tell headings from body text


@dataclass(frozen=True)
class TableBlock:
    rows: tuple[tuple[str, ...], ...]
    box: Box


Block = Line | TableBlock


@dataclass(frozen=True)
class Page:
    number: int  # 1-based physical page, what a PDF viewer's #page=N expects
    width: float
    height: float
    blocks: tuple[Block, ...]  # reading order: top to bottom

    @property
    def text(self) -> str:
        return "\n".join(b.text if isinstance(b, Line) else table_to_markdown(b.rows) for b in self.blocks)


@dataclass(frozen=True)
class ParsedDocument:
    pages: tuple[Page, ...]


@dataclass(frozen=True)
class FilingMeta:
    company: str
    title: str
    fiscal_year: int
    doc_type: DocType
    language: Language


@dataclass
class ChunkDraft:
    ordinal: int
    kind: ChunkKind
    section: str
    header: str  # contextual header: company, title, year and section, prepended for search
    content: str
    page_start: int
    page_end: int
    regions: list[Box] = field(default_factory=list)
    table_rows: tuple[tuple[str, ...], ...] | None = None

    @property
    def search_text(self) -> str:
        return f"{self.header}\n{self.content}"


def table_to_markdown(rows: tuple[tuple[str, ...], ...]) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    padded = [tuple(" ".join(c.split()) for c in r) + ("",) * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(padded[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join(lines)
