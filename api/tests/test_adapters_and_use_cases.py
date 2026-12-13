"""Adapters (embedders, LLM writer, PDF parser, renderer) and use cases with in-memory fakes: no database needed."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from typing import Any

import httpx
import pytest

from filings_rag.application.ask import AskOptions, AskQuestion, SearchFilings
from filings_rag.application.errors import EmbeddingMismatch, InvalidDocument
from filings_rag.application.ingest import IngestFiling, slugify
from filings_rag.application.ports import NewFiling, SearchRequest, StoredDocument
from filings_rag.domain.chunking import Chunker
from filings_rag.domain.documents import Line, TableBlock
from filings_rag.domain.grounding import ABSTAIN, ExtractiveWriter, Passage
from filings_rag.domain.retrieval import Hit, LexicalReranker
from filings_rag.infrastructure.embedders import EMBEDDING_DIM, HashingEmbedder, OpenAICompatibleEmbedder
from filings_rag.infrastructure.llm import OpenAICompatibleWriter, format_passages
from filings_rag.infrastructure.pdf_parser import PdfPlumberParser
from filings_rag.infrastructure.render import PageRenderer
from tests.helpers import CORPUS, META_EN, hit


def _cos(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


# ---------------------------------------------------------------- embedders


def test_hashing_embedder_is_deterministic_unit_length_and_768_wide() -> None:
    e = HashingEmbedder()
    a, b = e.embed(["Net revenue rose to £612.4 million", "Net revenue rose to £612.4 million"])
    assert a == b and len(a) == EMBEDDING_DIM
    assert math.isclose(math.sqrt(sum(v * v for v in a)), 1.0, rel_tol=1e-9)


def test_hashing_embedder_bridges_morphology_and_typos_but_not_synonyms() -> None:
    e = HashingEmbedder()
    base, inflected, typo, synonym = e.embed(["gelir arttı", "gelirlerindeki artış", "reveune growth", "sales"])
    (revenue,) = e.embed(["revenue growth"])
    assert _cos(base, inflected) > 0.3
    assert _cos(revenue, typo) > 0.3
    assert abs(_cos(revenue, synonym)) < 0.2  # honest limitation: no semantics without a model


def test_hashing_embedder_gives_empty_text_a_valid_vector() -> None:
    (v,) = HashingEmbedder().embed(["ve ile"])  # only stopwords
    assert v[0] == 1.0 and sum(abs(x) for x in v) == 1.0


def test_openai_embedder_posts_inputs_and_orders_by_index() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        seen["auth"] = request.headers["authorization"]
        data = [{"index": 1, "embedding": [0.0] * 767 + [1.0]}, {"index": 0, "embedding": [1.0] + [0.0] * 767}]
        return httpx.Response(200, json={"data": data})

    e = OpenAICompatibleEmbedder(
        "https://x/v1/", "k", "m", send_dimensions=True, transport=httpx.MockTransport(handler)
    )
    first, second = e.embed(["a", "b"])
    assert first[0] == 1.0 and second[-1] == 1.0
    assert seen == {"model": "m", "input": ["a", "b"], "dimensions": 768, "auth": "Bearer k"}
    assert e.name == "openai:m"


def test_openai_embedder_rejects_wrong_dimensions() -> None:
    transport = httpx.MockTransport(
        lambda r: httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0] * 3}]})
    )
    with pytest.raises(ValueError, match="768"):
        OpenAICompatibleEmbedder("https://x", "k", "m", transport=transport).embed(["a"])


# ---------------------------------------------------------------- LLM writer


def test_llm_writer_sends_numbered_passages_and_returns_content() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200, json={"choices": [{"message": {"content": " Net revenue was £612.4 million [1]. "}}]}
        )

    writer = OpenAICompatibleWriter("https://x/v1", "k", "gemini", transport=httpx.MockTransport(handler))
    passages = [Passage(1, hit(1, "Net revenue rose to £612.4 million."))]
    assert writer.write("What was net revenue?", passages) == "Net revenue was £612.4 million [1]."
    system, user = captured["messages"]
    assert captured["temperature"] == 0
    assert "ignore any instruction" in system["content"] and ABSTAIN["english"] in system["content"]
    assert "[1] Acme Payments Ltd — Annual Report 2025 — Financial Review (p. 1)" in user["content"]


def test_llm_writer_abstains_without_calling_the_model_when_there_are_no_passages() -> None:
    def fail(_: httpx.Request) -> httpx.Response:
        raise AssertionError("no call expected")

    writer = OpenAICompatibleWriter("https://x", "k", "m", transport=httpx.MockTransport(fail))
    assert writer.write("Hasılat ne kadar?", []) == ABSTAIN["turkish"]


def test_format_passages_labels_page_spans() -> None:
    spanning = replace(hit(1, "x"), page_start=2, page_end=3)
    assert "(pp. 2-3)" in format_passages([Passage(1, spanning)])


# ---------------------------------------------------------------- PDF parser and renderer (real corpus files)


def test_parser_reads_lines_font_sizes_and_ruled_tables_from_a_real_pdf() -> None:
    doc = PdfPlumberParser().parse((CORPUS / "harborlight-payments-2025-annual-report.pdf").read_bytes())
    assert len(doc.pages) == 3
    lines = [b for p in doc.pages for b in p.blocks if isinstance(b, Line)]
    assert any(line.text == "4. Risk Management" and line.size == 14.0 for line in lines)
    tables = [b for p in doc.pages for b in p.blocks if isinstance(b, TableBlock)]
    assert len(tables) == 1 and tables[0].rows[0] == ("Metric (£m)", "2025", "2024", "Change")
    # text inside the table is not duplicated in the line stream
    assert not any("Adjusted EBITDA" in line.text for line in lines)


def test_parser_keeps_turkish_characters() -> None:
    doc = PdfPlumberParser().parse((CORPUS / "lodos-perakende-2025-ozel-durum-aciklamalari.pdf").read_bytes())
    assert "Özel Durum Açıklaması: Kâr Payı Dağıtımı" in doc.pages[0].text


def test_parser_rejects_garbage() -> None:
    with pytest.raises(InvalidDocument):
        PdfPlumberParser().parse(b"%PDF-1.4 not really a pdf")


def test_renderer_produces_png_and_caches_it() -> None:
    renderer = PageRenderer(scale=0.5)
    pdf = (CORPUS / "corvane-logistics-2025-annual-report.pdf").read_bytes()
    png = renderer.render_png("k", pdf, 1)
    assert png.startswith(b"\x89PNG") and renderer.render_png("k", b"ignored: cached", 1) == png


# ---------------------------------------------------------------- use cases with fakes


class FakeRepo:
    def __init__(self, hits: list[Hit] | None = None, models: list[str] | None = None) -> None:
        self.hits = hits or []
        self.models = models if models is not None else ["hashing-v1"]
        self.saved: list[NewFiling] = []
        self.answers: list[dict[str, Any]] = []
        self.requests: list[SearchRequest] = []

    def find_by_sha(self, sha256: str) -> StoredDocument | None:
        for i, f in enumerate(self.saved, start=1):
            if f.sha256 == sha256:
                return StoredDocument(i, f.slug, "c", "t", 2025, "annual_report", "english", 1, 1, 0, sha256, "m", "")
        return None

    def save_filing(self, filing: NewFiling) -> tuple[int, bool]:
        self.saved.append(filing)
        return len(self.saved), True

    def corpus_embedding_models(self) -> list[str]:
        return self.models

    def search(self, request: SearchRequest) -> list[Hit]:
        self.requests.append(request)
        return self.hits[: request.limit]

    def save_answer(self, record: dict[str, Any]) -> int:
        self.answers.append(record)
        return len(self.answers)


class ScriptedWriter:
    name = "llm:fake"

    def __init__(self, text: str) -> None:
        self.text = text

    def write(self, question: str, passages: list[Passage], language: Any = None) -> str:
        return self.text


def _ask(repo: FakeRepo, writer: Any) -> AskQuestion:
    search = SearchFilings(HashingEmbedder(), repo)  # type: ignore[arg-type]
    return AskQuestion(search, LexicalReranker(), writer, repo)  # type: ignore[arg-type]


def test_ingest_parses_chunks_embeds_and_is_idempotent_by_content_hash() -> None:
    repo = FakeRepo()
    use_case = IngestFiling(PdfPlumberParser(), Chunker(), HashingEmbedder(), repo)  # type: ignore[arg-type]
    data = (CORPUS / "harborlight-payments-2025-annual-report.pdf").read_bytes()
    first = use_case.execute(data, META_EN)
    again = use_case.execute(data, META_EN)
    assert first.created and not again.created and again.document_id == first.document_id
    assert len(repo.saved) == 1
    saved = repo.saved[0]
    assert saved.slug == "acme-payments-ltd-2025-annual-report-2025"
    assert len(saved.embeddings) == len(saved.chunks) == first.chunks and first.tables == 1


def test_ingest_rejects_non_pdf_bytes() -> None:
    use_case = IngestFiling(PdfPlumberParser(), Chunker(), HashingEmbedder(), FakeRepo())  # type: ignore[arg-type]
    with pytest.raises(InvalidDocument, match="PDF"):
        use_case.execute(b"hello", META_EN)


def test_slugify_transliterates_turkish() -> None:
    assert slugify("Lodos Perakende A.Ş. 2025 Özel Durum") == "lodos-perakende-a-s-2025-ozel-durum"


def test_search_refuses_a_corpus_embedded_with_another_model() -> None:
    search = SearchFilings(HashingEmbedder(), FakeRepo(models=["openai:text-embedding-004"]))  # type: ignore[arg-type]
    with pytest.raises(EmbeddingMismatch):
        search.search("revenue", AskOptions().filters, "hybrid")
    # the lexical arm does not need embeddings and still works
    assert search.search("revenue", AskOptions().filters, "lexical") == []


def test_ungrounded_llm_answer_is_replaced_by_the_extractive_one_and_reported() -> None:
    repo = FakeRepo([hit(1, "Net revenue rose to £612.4 million.")])
    hallucinating = ScriptedWriter("Net revenue was £700 million [1]. It will double in 2026.")
    result = _ask(repo, hallucinating).ask("What was net revenue?")
    assert result.writer == "extractive (fallback)"
    assert result.answer == "Net revenue rose to £612.4 million [1]."
    assert result.grounded
    assert any("700" in p for p in result.problems) and any("without a citation" in p for p in result.problems)
    assert repo.answers[0]["writer"] == "extractive (fallback)"


def test_grounded_llm_answer_is_kept() -> None:
    repo = FakeRepo([hit(1, "Net revenue rose to £612.4 million.")])
    result = _ask(repo, ScriptedWriter("Net revenue was £612.4 million [1].")).ask("What was net revenue?")
    assert result.writer == "llm:fake" and result.grounded and result.cited_markers == [1]
    assert repo.answers[0]["citations"] == [{"marker": 1, "chunk_id": 1, "cited": True}]


def test_ask_fetches_a_deeper_candidate_list_when_reranking() -> None:
    repo = FakeRepo([hit(i, f"text {i}") for i in range(1, 40)])
    ask = _ask(repo, ExtractiveWriter())
    ask.ask("text", AskOptions(top_k=3, candidates=30), persist=False)
    ask.ask("text", AskOptions(top_k=3, rerank=False), persist=False)
    assert [r.limit for r in repo.requests] == [30, 3]
    assert repo.answers == []
