from __future__ import annotations

import itertools

import pytest

from filings_rag.domain.chunking import Chunker, ChunkingPolicy
from filings_rag.domain.documents import table_to_markdown
from filings_rag.domain.text import (
    content_stems,
    detect_language,
    fold,
    number_key,
    numbers,
    sentences,
    words,
    years,
)
from tests.helpers import META, PageWriter, document

# ---------------------------------------------------------------- text helpers


def test_fold_applies_turkish_dotted_and_dotless_i() -> None:
    assert fold("İSTANBUL") == "istanbul"
    assert fold("IŞIK") == "ışık"


def test_words_drop_apostrophe_suffixes_and_keep_decimal_numbers() -> None:
    assert words("Ledgerline'ın hasılatı 4.820,5 milyon TL'ye çıktı") == [
        "ledgerline",
        "hasılatı",
        "4.820,5",
        "milyon",
        "tl",
        "çıktı",
    ]
    assert words("Harborlight's take rate was 1.04%") == ["harborlight", "take", "rate", "was", "1.04"]


def test_prefix_stems_match_turkish_suffixes() -> None:
    assert set(content_stems("gelir")) == set(content_stems("gelirlerindeki")) == {"gelir"}
    assert "ne" not in content_stems("ne kadar gelir")  # stopwords removed


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("Şirketin hasılatı bir önceki yıla göre arttı ve kâr da yükseldi.", "turkish"),
        ("The company grew its revenue and the margin improved over the year.", "english"),
    ],
)
def test_detect_language(text: str, language: str) -> None:
    assert detect_language(text) == language


def test_numbers_compare_by_digits_across_locales() -> None:
    assert number_key("4.820,5") == number_key("4,820.5") == "48205"
    assert numbers("Hasılat %18,4 artarak 4.820,5 milyon TL oldu (1. bölüm)") == {"184", "48205"}


def test_sentences_do_not_split_after_company_abbreviations() -> None:
    text = "Defterhane Danışmanlık Ltd. Şti. payı %80 oldu. Corvane Logistics plc. The board met. A.Ş. Genel Kurulu toplandı."
    assert sentences(text) == [
        "Defterhane Danışmanlık Ltd. Şti. payı %80 oldu.",
        "Corvane Logistics plc. The board met.",
        "A.Ş. Genel Kurulu toplandı.",
    ]


def test_years() -> None:
    assert years("For 2026 we expect growth versus 2025 and 1999, but not 3025 or 12025") == {"2026", "2025", "1999"}


def test_table_to_markdown_pads_ragged_rows() -> None:
    md = table_to_markdown((("Metric", "2025", "2024"), ("Revenue", "612.4")))
    assert md.splitlines() == ["| Metric | 2025 | 2024 |", "|---|---|---|", "| Revenue | 612.4 |  |"]


# ---------------------------------------------------------------- chunking


def _report() -> list[PageWriter]:
    p1 = PageWriter(1).line("Acme Holding A.Ş.", 20.0)
    p1.heading("1. Genel Bakış").line("Acme bir yazılım şirketidir. Merkezi İstanbul'dadır.")
    p1.paragraph_break().line("Şirket 1.240 kişi istihdam etmektedir.")
    p1.heading("2. Finansal Özet").line("Hasılat 4.820,5 milyon TL oldu ve büyüme").line(
        "%18,4 olarak gerçekleşti ve bu"
    )
    p1.furniture("Acme Holding A.Ş. · 2025 Faaliyet Raporu", "Sayfa 1")
    p2 = PageWriter(2).line("dönem için yönetimin hedefinin üzerinde kaldı.")
    p2.table([["Gösterge", "2025", "2024"], ["Hasılat", "4.820,5", "4.071,4"], ["FAVÖK", "1.026,8", "838,7"]])
    p2.line("Net borç azaldı.")
    p2.furniture("Acme Holding A.Ş. · 2025 Faaliyet Raporu", "Sayfa 2")
    return [p1, p2]


def test_chunks_follow_sections_and_drop_running_headers_and_footers() -> None:
    chunks = Chunker().chunk(document(*_report()), META)
    sections = [c.section for c in chunks]
    # the title has no body text of its own, so it yields no chunk
    assert sections == ["1. Genel Bakış", "2. Finansal Özet", "2. Finansal Özet", "2. Finansal Özet"]
    text = " ".join(c.content for c in chunks)
    assert "Sayfa" not in text and "Faaliyet Raporu" not in text


def test_paragraph_continues_across_a_page_break_with_a_region_per_page() -> None:
    chunks = Chunker().chunk(document(*_report()), META)
    spanning = next(c for c in chunks if "Hasılat 4.820,5" in c.content)
    assert "Hasılat 4.820,5 milyon TL oldu ve büyüme %18,4 olarak gerçekleşti" in spanning.content
    assert (spanning.page_start, spanning.page_end) == (1, 2)
    assert [r.page for r in spanning.regions] == [1, 2]


def test_tables_become_their_own_markdown_chunks_with_rows_kept() -> None:
    chunks = Chunker().chunk(document(*_report()), META)
    table = next(c for c in chunks if c.kind == "table")
    assert table.content.startswith("| Gösterge | 2025 | 2024 |")
    assert table.table_rows is not None and table.table_rows[1] == ("Hasılat", "4.820,5", "4.071,4")
    assert table.page_start == table.page_end == 2
    # the paragraph after the table is a separate text chunk of the same section
    assert chunks[-1].content == "Net borç azaldı." and chunks[-1].section == "2. Finansal Özet"


def test_paragraph_breaks_are_kept_inside_a_chunk() -> None:
    chunks = Chunker().chunk(document(*_report()), META)
    overview = next(c for c in chunks if c.section == "1. Genel Bakış")
    assert (
        overview.content
        == "Acme bir yazılım şirketidir. Merkezi İstanbul'dadır.\n\nŞirket 1.240 kişi istihdam etmektedir."
    )


def test_contextual_header_names_company_title_and_section() -> None:
    chunk = next(c for c in Chunker().chunk(document(*_report()), META) if c.section == "1. Genel Bakış")
    assert chunk.header == "Acme Holding A.Ş. · 2025 Faaliyet Raporu · 1. Genel Bakış"
    assert chunk.search_text.startswith(chunk.header + "\n")


def test_long_sections_split_on_sentences_with_overlap() -> None:
    page = PageWriter(1).heading("Risk")
    for i in range(12):
        page.line(f"Risk cümlesi numara {i} burada sekiz kelime var.")
    chunks = Chunker(ChunkingPolicy(max_tokens=30, overlap_tokens=10)).chunk(document(page), META)
    assert len(chunks) > 3
    assert all(len(c.content.split()) <= 30 for c in chunks)
    for previous, current in itertools.pairwise(chunks):
        last_sentence = previous.content.split(". ")[-1]
        assert current.content.startswith(last_sentence.rstrip(".")), "the next chunk repeats the boundary sentence"
    every = " ".join(c.content for c in chunks)
    assert all(f"numara {i} " in every for i in range(12))


def test_overlap_never_produces_a_chunk_that_only_repeats_the_previous_one() -> None:
    page = PageWriter(1).heading("A")
    for i in range(5):
        page.line(f"Cümle {i} dört kelime.")
    page.heading("B").line("Yeni bölüm.")
    chunks = Chunker(ChunkingPolicy(max_tokens=8, overlap_tokens=4)).chunk(document(page), META)
    contents = [c.content for c in chunks]
    assert len(contents) == len(set(contents))
    assert chunks[-1].section == "B" and chunks[-1].content == "Yeni bölüm."


def test_large_tables_are_split_with_the_header_repeated() -> None:
    rows = [["Mağaza", "Şehir"]] + [[f"M{i}", "Ankara"] for i in range(7)]
    page = PageWriter(1).heading("Mağazalar").line("Mağaza listesi aşağıdadır.").table(rows)
    chunks = Chunker(ChunkingPolicy(table_max_rows=3)).chunk(document(page), META)
    tables = [c for c in chunks if c.kind == "table"]
    assert len(tables) == 3
    assert all(c.content.startswith("| Mağaza | Şehir |") for c in tables)


def test_hyphenated_words_are_rejoined() -> None:
    page = PageWriter(1).heading("X").line("Konsolide fi-").line("nansal tablolar hazırlandı.")
    (chunk,) = Chunker().chunk(document(page), META)
    assert chunk.content == "Konsolide finansal tablolar hazırlandı."
