"""Layout-aware chunking: PDF lines -> sections -> paragraphs -> sentence-packed chunks with page regions.

Decisions (see docs/adr/0002-layout-aware-chunking.md):
- Headings are detected from font size relative to the body text, not from regexes, so numbering styles do not matter.
- Running headers/footers are dropped: lines in the top/bottom page margin, or lines that repeat on most pages.
- A chunk never crosses a section boundary (a section is the unit people cite), but may cross a page boundary when a
  paragraph does: page_start/page_end and one highlight region per page are kept.
- Chunks are packed from whole sentences up to a token budget, preferring paragraph boundaries; when a section has
  to be split, the next chunk repeats the last sentence(s) as overlap so a fact at a boundary is not cut in half.
- Tables become their own chunks (Markdown, header row repeated if split) so numbers stay next to their labels.
- Every chunk gets a contextual header (company, title, section) that is searched along with the body: "net profit"
  in a 2024 report and in a 2025 report then differ by more than their page numbers.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from statistics import median

from filings_rag.domain.documents import (
    Box,
    ChunkDraft,
    FilingMeta,
    Line,
    ParsedDocument,
    TableBlock,
    table_to_markdown,
)
from filings_rag.domain.text import count_tokens, sentence_spans

_DIGITS = re.compile(r"\d+")
_TERMINAL = (".", ":", "!", "?")
_SAME_SIZE = 0.5  # points


@dataclass(frozen=True)
class ChunkingPolicy:
    max_tokens: int = 110
    overlap_tokens: int = 25
    heading_size_ratio: float = 1.15  # a line this much larger than body text is a heading
    paragraph_gap_ratio: float = 0.6  # vertical gap (in font sizes) that starts a new paragraph
    margin_ratio: float = 0.05  # top/bottom band of the page treated as running header/footer
    boilerplate_page_share: float = 0.5  # a line repeated on this share of pages is boilerplate
    table_max_rows: int = 25


@dataclass
class _Sentence:
    text: str
    boxes: list[Box]
    paragraph: int

    @property
    def tokens(self) -> int:
        return count_tokens(self.text)


@dataclass
class _Paragraph:
    lines: list[Line] = field(default_factory=list)

    def sentences(self, paragraph_id: int) -> list[_Sentence]:
        text_parts: list[str] = []
        spans: list[tuple[int, int, Box]] = []
        cursor = 0
        for line in self.lines:
            piece = line.text.strip()
            if text_parts and text_parts[-1].endswith("-") and piece[:1].islower():
                text_parts[-1] = text_parts[-1][:-1]  # re-join a hyphenated word
                cursor -= 1
            elif text_parts:
                text_parts.append(" ")
                cursor += 1
            spans.append((cursor, cursor + len(piece), line.box))
            text_parts.append(piece)
            cursor += len(piece)
        text = "".join(text_parts)
        result: list[_Sentence] = []
        for start, end in sentence_spans(text):
            boxes = [box for (s, e, box) in spans if s < end and e > start]
            result.append(_Sentence(text[start:end].strip(), _merge_per_page(boxes), paragraph_id))
        return result


def _merge_per_page(boxes: list[Box]) -> list[Box]:
    merged: dict[int, Box] = {}
    for box in boxes:
        merged[box.page] = merged[box.page].union(box) if box.page in merged else box
    return [merged[p] for p in sorted(merged)]


def _normalize_boilerplate(text: str) -> str:
    return _DIGITS.sub("#", " ".join(text.split()).lower())


class Chunker:
    def __init__(self, policy: ChunkingPolicy | None = None) -> None:
        self.policy = policy or ChunkingPolicy()

    def chunk(self, document: ParsedDocument, meta: FilingMeta) -> list[ChunkDraft]:
        body_size = self._body_size(document)
        boilerplate = self._boilerplate(document)
        builder = _ChunkBuilder(self.policy, meta)
        paragraph = _Paragraph()
        heading_lines: list[str] = []
        heading_size = 0.0
        last_line: Line | None = None

        def end_paragraph() -> None:
            nonlocal paragraph
            if paragraph.lines:
                builder.add_paragraph(paragraph)
            paragraph = _Paragraph()

        for page in document.pages:
            for block in page.blocks:
                if isinstance(block, TableBlock):
                    end_paragraph()
                    if heading_lines:
                        builder.start_section(" ".join(heading_lines))
                        heading_lines = []
                    builder.add_table(block)
                    last_line = None
                    continue
                if self._is_furniture(block, page.height, boilerplate):
                    continue
                if block.size >= body_size * self.policy.heading_size_ratio and len(block.text) < 120:
                    end_paragraph()
                    if heading_lines and abs(block.size - heading_size) > _SAME_SIZE:
                        # a title followed by a smaller heading: two headings, not one two-line heading
                        builder.start_section(" ".join(heading_lines))
                        heading_lines = []
                    heading_lines.append(block.text.strip())
                    heading_size = block.size
                    last_line = None
                    continue
                if heading_lines:
                    builder.start_section(" ".join(heading_lines))
                    heading_lines = []
                if last_line is not None and self._starts_paragraph(last_line, block):
                    end_paragraph()
                paragraph.lines.append(block)
                last_line = block
        end_paragraph()
        if heading_lines:
            builder.start_section(" ".join(heading_lines))
        return builder.finish()

    def _body_size(self, document: ParsedDocument) -> float:
        sizes = [b.size for p in document.pages for b in p.blocks if isinstance(b, Line)]
        return median(sizes) if sizes else 10.0

    def _boilerplate(self, document: ParsedDocument) -> set[str]:
        if len(document.pages) < 2:
            return set()
        threshold = max(2, math.ceil(len(document.pages) * self.policy.boilerplate_page_share))
        seen: dict[str, set[int]] = {}
        for page in document.pages:
            for block in page.blocks:
                if isinstance(block, Line):
                    seen.setdefault(_normalize_boilerplate(block.text), set()).add(page.number)
        return {text for text, pages in seen.items() if len(pages) >= threshold}

    def _is_furniture(self, line: Line, page_height: float, boilerplate: set[str]) -> bool:
        band = page_height * self.policy.margin_ratio
        in_margin = line.box.bottom < band or line.box.top > page_height - band
        return in_margin or _normalize_boilerplate(line.text) in boilerplate

    def _starts_paragraph(self, previous: Line, line: Line) -> bool:
        if line.box.page != previous.box.page:
            # a paragraph that did not end with a full stop continues on the next page
            return previous.text.rstrip().endswith(_TERMINAL)
        gap = line.box.top - previous.box.bottom
        return gap > self.policy.paragraph_gap_ratio * line.size


class _ChunkBuilder:
    def __init__(self, policy: ChunkingPolicy, meta: FilingMeta) -> None:
        self.policy = policy
        self.meta = meta
        self.section = meta.title
        self.chunks: list[ChunkDraft] = []
        self.current: list[_Sentence] = []
        self.carried = 0  # leading sentences of `current` repeated from the previous chunk as overlap
        self.paragraph_counter = 0

    @property
    def header(self) -> str:
        return f"{self.meta.company} · {self.meta.title} · {self.section}"

    def start_section(self, heading: str) -> None:
        self._flush(overlap=False)
        self.section = heading

    def add_paragraph(self, paragraph: _Paragraph) -> None:
        self.paragraph_counter += 1
        sentences = paragraph.sentences(self.paragraph_counter)
        if not sentences:
            return
        current_tokens = sum(s.tokens for s in self.current)
        whole = sum(s.tokens for s in sentences)
        if len(self.current) > self.carried and current_tokens + whole > self.policy.max_tokens:
            self._flush(overlap=True)  # prefer to break at the paragraph boundary
        for sentence in sentences:
            if self.current and sum(s.tokens for s in self.current) + sentence.tokens > self.policy.max_tokens:
                self._flush(overlap=True)
            self.current.append(sentence)

    def add_table(self, table: TableBlock) -> None:
        self._flush(overlap=False)
        rows = table.rows
        if not rows:
            return
        header, body = rows[0], rows[1:]
        step = max(1, self.policy.table_max_rows)
        for start in range(0, max(1, len(body)), step):
            part = (header, *body[start : start + step])
            self.chunks.append(
                ChunkDraft(
                    ordinal=len(self.chunks),
                    kind="table",
                    section=self.section,
                    header=self.header,
                    content=table_to_markdown(part),
                    page_start=table.box.page,
                    page_end=table.box.page,
                    regions=[table.box],
                    table_rows=part,
                )
            )

    def finish(self) -> list[ChunkDraft]:
        self._flush(overlap=False)
        return self.chunks

    def _flush(self, *, overlap: bool) -> None:
        sentences = self.current
        if len(sentences) <= self.carried:  # nothing new since the last chunk: drop the carried overlap
            self.current, self.carried = [], 0
            return
        paragraphs: list[list[str]] = []
        last_paragraph = None
        for s in sentences:
            if s.paragraph != last_paragraph:
                paragraphs.append([])
                last_paragraph = s.paragraph
            paragraphs[-1].append(s.text)
        regions = _merge_per_page([b for s in sentences for b in s.boxes])
        self.chunks.append(
            ChunkDraft(
                ordinal=len(self.chunks),
                kind="text",
                section=self.section,
                header=self.header,
                content="\n\n".join(" ".join(p) for p in paragraphs),
                page_start=regions[0].page,
                page_end=regions[-1].page,
                regions=regions,
            )
        )
        self.current = self._tail(sentences) if overlap else []
        self.carried = len(self.current)

    def _tail(self, sentences: list[_Sentence]) -> list[_Sentence]:
        tail: list[_Sentence] = []
        budget = self.policy.overlap_tokens
        for sentence in reversed(sentences[1:]):  # never carry the whole chunk over
            if sentence.tokens > budget:
                break
            tail.insert(0, sentence)
            budget -= sentence.tokens
        return tail
