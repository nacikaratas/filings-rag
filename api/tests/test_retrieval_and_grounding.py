from __future__ import annotations

import pytest

from filings_rag.domain.evaluation import (
    EvalQuestion,
    contains_fact,
    is_relevant,
    percentile,
    recall_at,
    reciprocal_rank,
    summarize,
)
from filings_rag.domain.grounding import ABSTAIN, ExtractiveWriter, Passage, check_citations, is_abstention
from filings_rag.domain.retrieval import RRF_K, LexicalReranker, asks_for_quantity, rrf
from tests.helpers import hit

# ---------------------------------------------------------------- fusion


def test_rrf_rewards_agreement_between_arms() -> None:
    fused = rrf({"lexical": [1, 2, 3], "vector": [3, 4, 1]})
    order = [item for item, _ in fused]
    assert order[:2] == [1, 3]  # in both lists beats rank 1 in a single list
    assert dict(fused)[1] == pytest.approx(1 / (RRF_K + 1) + 1 / (RRF_K + 3))
    assert dict(fused)[2] == pytest.approx(1 / (RRF_K + 2))


def test_rrf_breaks_ties_on_the_smaller_id_like_the_sql() -> None:
    assert [i for i, _ in rrf({"a": [9], "b": [4]})] == [4, 9]


def test_rrf_of_nothing_is_empty() -> None:
    assert rrf({"lexical": [], "vector": []}) == []


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How much did revenue grow?", True),
        ("Hasılat ne kadar arttı?", True),
        ("Kâr payı oranı %45 mi?", True),
        ("Who is the chair?", False),
    ],
)
def test_asks_for_quantity(question: str, expected: bool) -> None:
    assert asks_for_quantity(question) is expected


# ---------------------------------------------------------------- reranker


def test_reranker_prefers_full_coverage_over_first_stage_rank() -> None:
    hits = [
        hit(1, "Revenue figures are discussed in the next section.", rrf=0.033),
        hit(2, "The fraud loss rate was 2.1 basis points of payment volume.", rrf=0.020),
    ]
    reranked = LexicalReranker().rerank("What was the fraud loss rate?", hits)
    assert [h.chunk_id for h in reranked] == [2, 1]
    assert reranked[0].rerank_score is not None and reranked[0].rerank_score > (reranked[1].rerank_score or 0)


def test_reranker_rewards_tight_proximity() -> None:
    near = hit(1, "Net revenue rose to 612 million. Unrelated words follow here.", rrf=0.02)
    far = hit(2, "Net income was stable. " + "filler " * 40 + "revenue was reported.", rrf=0.02)
    assert LexicalReranker().rerank("net revenue", [far, near])[0].chunk_id == 1


def test_reranker_uses_company_and_year_from_the_passage_context() -> None:
    other = hit(1, "Revenue rose to 1,284.6 million.", company="Corvane Logistics plc", rrf=0.03)
    asked = hit(2, "Revenue rose to 612.4 million.", company="Harborlight Payments Ltd", rrf=0.03)
    assert LexicalReranker().rerank("Harborlight revenue", [other, asked])[0].chunk_id == 2


def test_reranker_handles_empty_input() -> None:
    assert LexicalReranker().rerank("anything", []) == []


# ---------------------------------------------------------------- citation check


def _passages() -> list[Passage]:
    return [
        Passage(1, hit(10, "Net revenue rose to £612.4 million in 2025.")),
        Passage(2, hit(11, "The fraud loss rate was 2.1 basis points.", section="Risk")),
    ]


def test_well_cited_answer_is_grounded() -> None:
    report = check_citations("Net revenue was £612.4 million [1]. Fraud losses were 2.1 basis points [2].", _passages())
    assert report.grounded and report.cited_markers == (1, 2) and report.problems == []


def test_marker_outside_the_passages_is_rejected() -> None:
    report = check_citations("Net revenue was £612.4 million [3].", _passages())
    assert not report.grounded and report.invalid_markers == (3,)


def test_sentence_without_marker_is_rejected() -> None:
    report = check_citations("Net revenue was £612.4 million [1]. Margins will double next year.", _passages())
    assert not report.grounded and len(report.uncited_sentences) == 1


def test_number_not_in_the_cited_passage_is_rejected() -> None:
    # 612.4 is real, but it is in passage 1 and the sentence cites passage 2
    report = check_citations("Net revenue was £612.4 million [2].", _passages())
    assert not report.grounded and report.unsupported_numbers == ("6124",)


def test_number_formats_differ_but_digits_match() -> None:
    passages = [Passage(1, hit(1, "Hasılat 4.820,5 milyon TL oldu."))]
    assert check_citations("Revenue was TL 4,820.5 million [1].", passages).grounded


def test_marker_before_or_after_the_full_stop_both_count() -> None:
    assert check_citations("Net revenue was £612.4 million. [1]", _passages()).grounded


def test_abstention_is_grounded() -> None:
    report = check_citations(ABSTAIN["english"], _passages())
    assert report.grounded and report.abstained and is_abstention(ABSTAIN["turkish"])


def test_empty_answer_is_not_grounded() -> None:
    assert not check_citations("", _passages()).grounded


# ---------------------------------------------------------------- extractive writer


def test_extractive_writer_quotes_the_sentence_with_the_figure() -> None:
    passages = [
        Passage(1, hit(1, "We focused on discipline. Net revenue rose to £612.4 million, up 22.9%.")),
        Passage(2, hit(2, "The fraud loss rate was 2.1 basis points.", section="Risk")),
    ]
    answer = ExtractiveWriter().write("What was net revenue?", passages)
    assert answer == "Net revenue rose to £612.4 million, up 22.9% [1]."
    assert check_citations(answer, passages).grounded


def test_extractive_writer_abstains_when_nothing_matches() -> None:
    answer = ExtractiveWriter().write("How many employees work in Germany?", _passages())
    assert answer == ABSTAIN["english"]


def test_extractive_writer_answers_in_the_question_language() -> None:
    assert ExtractiveWriter().write("Almanya'daki çalışan sayısı kaç?", _passages()) == ABSTAIN["turkish"]


def test_extractive_writer_never_quotes_another_company_than_the_one_asked() -> None:
    passages = [
        Passage(1, hit(1, "Net profit was 301.5 million in 2023.", company="Ledgerline Holding A.Ş.")),
        Passage(2, hit(2, "Stores reached 612.", company="Lodos Perakende A.Ş.", document_id=2)),
    ]
    assert is_abstention(ExtractiveWriter().write("What was Lodos Perakende's net profit in 2023?", passages))


def test_extractive_writer_penalizes_sentences_about_another_year() -> None:
    passages = [
        Passage(1, hit(1, "For 2026 we expect net revenue of 700 million.")),
        Passage(2, hit(2, "Net revenue was 612.4 million.")),
    ]
    assert ExtractiveWriter().write("What was net revenue in 2025?", passages).endswith("[2].")


def test_extractive_writer_reads_table_rows_with_their_column_labels() -> None:
    table = "| Metric | 2025 | 2024 |\n|---|---|---|\n| Revenue | 612.4 | 498.1 |\n| Free cash flow | 88.0 | 52.4 |"
    passages = [Passage(1, hit(1, table, kind="table", section="Financial Highlights"))]
    answer = ExtractiveWriter().write("What was free cash flow?", passages)
    assert answer == "Free cash flow — 2025: 88.0; 2024: 52.4 [1]."
    assert check_citations(answer, passages).grounded


def test_extractive_writer_adds_a_second_sentence_only_from_the_same_filing() -> None:
    passages = [
        Passage(1, hit(1, "Dividend per share was 6.4 pence.", document_id=1)),
        Passage(2, hit(2, "Dividend per share was 9.6 pence.", document_id=2)),
    ]
    answer = ExtractiveWriter().write("What was the dividend per share?", passages)
    assert answer == "Dividend per share was 6.4 pence [1]."


# ---------------------------------------------------------------- evaluation metrics


def test_contains_fact_by_digits_or_text() -> None:
    assert contains_fact("Hasılat 4.820,5 milyon TL", "4,820.5")
    assert contains_fact("Uzun vadeli not A+(tr) oldu", "a+(TR)")
    assert not contains_fact("Revenue 612.4", "612.5")


def test_relevance_requires_the_right_filing_and_every_fact() -> None:
    q = EvalQuestion("q", "?", "english", ("harborlight",), ("2.1", "basis points"))
    assert is_relevant("loss rate 2.1 basis points", "harborlight", q)
    assert not is_relevant("loss rate 2.1 basis points", "corvane", q)
    assert not is_relevant("loss rate 2.1", "harborlight", q)
    assert not EvalQuestion("u", "?", "english", (), ()).answerable


def test_recall_mrr_and_summary() -> None:
    assert recall_at([False, True], 1) == 0.0 and recall_at([False, True], 2) == 1.0
    assert reciprocal_rank([False, False, True]) == pytest.approx(1 / 3)
    assert reciprocal_rank([False]) == 0.0
    score = summarize([[True], [False, True], [False] * 10])
    assert score.recall[1] == pytest.approx(1 / 3, abs=1e-4) and score.recall[3] == pytest.approx(
        2 / 3, abs=1e-4
    )  # rounded
    assert score.mrr == pytest.approx(0.5)
    assert summarize([]).n == 0


def test_percentile() -> None:
    assert percentile([5.0, 1.0, 3.0], 0.5) == 3.0
    assert percentile([], 0.9) == 0.0
