"""Retrieval and answer metrics. Relevance is decided by content, not by hand-labelled chunk ids, so the gold set
survives re-chunking: a chunk is relevant when it belongs to the expected filing and contains every expected fact."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean

from filings_rag.domain.text import fold, number_key, numbers

K_VALUES = (1, 3, 5, 10)


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    language: str
    filings: tuple[str, ...]  # slugs of the filings that state the answer; empty = unanswerable from the corpus
    facts: tuple[str, ...]  # strings the relevant chunk and a correct answer must contain
    kind: str = "fact"  # fact | table | paraphrase | cross_lingual | filter | unanswerable

    @property
    def answerable(self) -> bool:
        return bool(self.filings)


def contains_fact(text: str, fact: str) -> bool:
    """Numbers compare by digits (locale-agnostic), words case-insensitively with Turkish I rules."""
    if any(ch.isdigit() for ch in fact):
        return number_key(fact) in numbers(text) or fold(fact) in fold(text)
    return fold(fact) in fold(text)


def is_relevant(text: str, slug: str, question: EvalQuestion) -> bool:
    return slug in question.filings and all(contains_fact(text, f) for f in question.facts)


def recall_at(relevance: Sequence[bool], k: int) -> float:
    return 1.0 if any(relevance[:k]) else 0.0


def reciprocal_rank(relevance: Sequence[bool]) -> float:
    for index, relevant in enumerate(relevance, start=1):
        if relevant:
            return 1.0 / index
    return 0.0


@dataclass(frozen=True)
class RetrievalScore:
    recall: dict[int, float]
    mrr: float
    n: int


def summarize(relevance_lists: Sequence[Sequence[bool]]) -> RetrievalScore:
    if not relevance_lists:
        return RetrievalScore({k: 0.0 for k in K_VALUES}, 0.0, 0)
    return RetrievalScore(
        recall={k: round(mean(recall_at(r, k) for r in relevance_lists), 4) for k in K_VALUES},
        mrr=round(mean(reciprocal_rank(r) for r in relevance_lists), 4),
        n=len(relevance_lists),
    )


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[index]
