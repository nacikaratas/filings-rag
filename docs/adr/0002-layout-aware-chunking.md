# ADR 0002: Layout-aware chunking with contextual headers and page regions

**Status:** accepted · **Date:** 2026-12-13

## Context

The product promise is "every sentence of the answer cites a page". That makes chunking a correctness concern, not a tuning knob:

- a chunk has to know **which page(s)** it came from, and **where** on the page, to show the evidence;
- a figure in a table is meaningless without its row and column labels;
- annual reports repeat the same section names every year ("Finansal Özet", "Financial Highlights"), so "net profit" in the 2024 report and in the 2025 report look identical to a retriever;
- running headers and footers ("Ledgerline Holding A.Ş. · 2025 Faaliyet Raporu | Sayfa 3") appear on every page and would pollute every chunk.

Fixed-size character windows (the common default) satisfy none of these.

## Decision

`domain/chunking.py` works on the parser's **lines with boxes and font sizes** (pdfplumber), not on extracted text:

1. **Headings by font size** relative to the body (median) size, not by regex, so numbering styles do not matter. A title followed by a smaller heading is two headings, not one (a unit test caught this).
2. **Furniture removal**: lines in the top/bottom 5% of the page, or lines repeating on at least half of the pages (digits normalized, so "Sayfa 1/2/3" match), are dropped.
3. **Paragraphs** from vertical gaps; a paragraph that does not end with a full stop continues on the next page.
4. **Chunks never cross a section** (sections are what people cite) but may cross a page; they keep `page_start`, `page_end` and **one highlight box per page**, from the union of the boxes of the lines they contain.
5. **Sentence packing** to a 110-word budget, preferring paragraph boundaries; when a section must be split, the next chunk repeats the last sentence(s) (≤ 25 words) so a fact at the boundary is not cut in half. Sentence splitting is abbreviation-aware ("Ltd. Şti.", "A.Ş.", "plc."); without that, the citation checker flagged the second half of "Defterhane Danışmanlık Ltd. Şti." as an uncited sentence (found by the evaluation).
6. **Tables are separate chunks** (Markdown, header row repeated when split) and their cells are kept as JSONB (`extracted_tables`). Text inside a table's bounding box is removed from the line stream, so a figure is indexed once.
7. **Contextual header**: every chunk is searched as `"{company} · {title} · {section}\n{body}"`. The header is indexed with weight B, the body with weight A.

## Consequences

- The UI can draw exactly what was cited on the rendered page (Documents tab, Ask tab).
- Filters and the contextual header together keep the 2024 and 2025 reports apart; the "filter" questions of the evaluation score 100% recall@5 in every retriever.
- The heuristics assume a text layer and a single-column layout. Scanned PDFs are rejected with a clear error ("OCR it first"); multi-column layouts would need column detection (roadmap).
- Word count is the size unit, not model tokens: chunk sizes do not change when the embedding model does.
