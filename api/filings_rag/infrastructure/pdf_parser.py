"""pdfplumber adapter: PDF bytes -> ParsedDocument (lines with boxes and font sizes, ruled tables as rows).

Text inside a detected table is removed from the line stream, so a figure is indexed once (in its table chunk),
not twice (once as a jumble of cells in the surrounding paragraph).
"""

from __future__ import annotations

import io
from statistics import median
from typing import Any

import pdfplumber

from filings_rag.application.errors import InvalidDocument
from filings_rag.domain.documents import Block, Box, Line, Page, ParsedDocument, TableBlock

MAX_PAGES = 400


class PdfPlumberParser:
    def parse(self, data: bytes) -> ParsedDocument:
        try:
            pdf = pdfplumber.open(io.BytesIO(data))
        except Exception as exc:  # pdfminer raises a zoo of exception types for broken files
            raise InvalidDocument(f"not a readable PDF: {exc.__class__.__name__}") from exc
        with pdf:
            if len(pdf.pages) > MAX_PAGES:
                raise InvalidDocument(f"too many pages ({len(pdf.pages)} > {MAX_PAGES})")
            pages = tuple(self._page(index + 1, page) for index, page in enumerate(pdf.pages))
        if not any(p.blocks for p in pages):
            raise InvalidDocument("the PDF has no text layer (scanned image?); OCR it first")
        return ParsedDocument(pages)

    def _page(self, number: int, page: Any) -> Page:
        blocks: list[Block] = []
        tables = page.find_tables()
        outside = page
        for table in tables:
            rows = tuple(tuple((cell or "").strip() for cell in row) for row in table.extract())
            rows = tuple(r for r in rows if any(r))
            if rows:
                x0, top, x1, bottom = table.bbox
                blocks.append(TableBlock(rows, Box(number, x0, top, x1, bottom)))
            outside = outside.outside_bbox(table.bbox)
        for line in outside.extract_text_lines(strip=True, return_chars=True):
            text = " ".join(line["text"].split())
            if not text:
                continue
            size = median(c["size"] for c in line["chars"]) if line["chars"] else 0.0
            blocks.append(Line(text, Box(number, line["x0"], line["top"], line["x1"], line["bottom"]), round(size, 2)))
        blocks.sort(key=lambda b: (b.box.top, b.box.x0))
        return Page(number, float(page.width), float(page.height), tuple(blocks))
