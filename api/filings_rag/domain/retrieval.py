"""Retrieval value objects, Reciprocal Rank Fusion and the offline lexical reranker.

The production fusion runs inside PostgreSQL (one SQL statement, see infrastructure/pg.py). `rrf` here is the same
formula in plain Python: the integration tests assert that both produce the same order, so the SQL can be trusted.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

from filings_rag.domain.text import content_stems, fold, words

RRF_K = 60  # the constant from Cormack et al. (2009); dampens the advantage of rank 1 over rank 2
QUANTITY_CUES = frozenset(
    [
        "how",
        "much",
        "many",
        "what",
        "percent",
        "percentage",
        "rate",
        "ratio",
        "total",
        "ne",
        "kadar",
        "kaç",
        "yüzde",
        "oran",
        "oranı",
        "tutar",
        "tutarı",
        "toplam",
    ]
)

SearchMode = Literal["lexical", "vector", "hybrid"]


@dataclass(frozen=True)
class SearchFilters:
    company: str | None = None
    fiscal_year: int | None = None
    language: str | None = None
    document_id: int | None = None


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    document_id: int
    company: str
    title: str
    fiscal_year: int
    section: str
    kind: str
    content: str
    page_start: int
    page_end: int
    lexical_rank: int | None = None
    vector_rank: int | None = None
    lexical_score: float | None = None
    vector_distance: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    regions: tuple[dict[str, float], ...] = field(default_factory=tuple)

    @property
    def context(self) -> str:
        """Who/when/where the passage comes from: questions name the company and year, passages rarely repeat them."""
        return f"{self.company} {self.title} {self.fiscal_year} {self.section}"

    @property
    def pages_label(self) -> str:
        return f"p. {self.page_start}" if self.page_start == self.page_end else f"pp. {self.page_start}-{self.page_end}"


def rrf(rankings: dict[str, list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Fuse ranked id lists: score(d) = sum over lists of 1 / (k + rank). Ties break on the smaller id (as in SQL)."""
    scores: dict[int, float] = {}
    for ranked in rankings.values():
        for rank, item in enumerate(ranked, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def asks_for_quantity(question: str) -> bool:
    tokens = set(words(question))
    return bool(tokens & QUANTITY_CUES) or "%" in question


class LexicalReranker:
    """Offline reranker: rescoring the fused top-N with signals the first stage cannot see cheaply.

    - coverage: share of distinct question stems present in the chunk (first-stage scores reward repetition instead)
    - proximity: how tightly the matched stems cluster (a sentence that contains all of them beats a page that does)
    - numbers: a chunk with figures when the question asks for an amount or a rate
    - fusion prior: the RRF score, so the first stage still breaks ties
    A cross-encoder or an LLM judge can replace this behind the same port (application/ports.py: Reranker).
    """

    name = "lexical"

    def __init__(self, weights: tuple[float, float, float, float] = (0.55, 0.2, 0.1, 0.15)) -> None:
        self.weights = weights

    def rerank(self, question: str, hits: list[Hit]) -> list[Hit]:
        if not hits:
            return []
        wants_number = asks_for_quantity(question)
        best_rrf = max(h.rrf_score for h in hits) or 1.0
        scored = [replace(h, rerank_score=round(self._score(question, h, wants_number, best_rrf), 6)) for h in hits]
        return sorted(scored, key=lambda h: (-(h.rerank_score or 0.0), -h.rrf_score, h.chunk_id))

    def _score(self, question: str, hit: Hit, wants_number: bool, best_rrf: float) -> float:
        query = set(content_stems(question))
        body = content_stems(f"{hit.context} {hit.content}")
        if not query:
            return hit.rrf_score / best_rrf
        present = query & set(body)
        coverage = len(present) / len(query)
        proximity = _proximity(body, present)
        has_number = any(ch.isdigit() for ch in hit.content)
        number_signal = 1.0 if wants_number and has_number else 0.0
        w_cov, w_prox, w_num, w_prior = self.weights
        return w_cov * coverage + w_prox * proximity + w_num * number_signal + w_prior * (hit.rrf_score / best_rrf)


def _proximity(body: list[str], present: set[str]) -> float:
    """1.0 when all matched stems fall inside a window of their own size, decaying as the window widens."""
    if len(present) < 2:
        return 1.0 if present else 0.0
    best = len(body)
    positions = [(i, s) for i, s in enumerate(body) if s in present]
    counts: dict[str, int] = {}
    left = 0
    for pos, stem_ in positions:
        counts[stem_] = counts.get(stem_, 0) + 1
        while len(counts) == len(present):
            best = min(best, pos - positions[left][0] + 1)
            left_stem = positions[left][1]
            counts[left_stem] -= 1
            if counts[left_stem] == 0:
                del counts[left_stem]
            left += 1
    return min(1.0, len(present) / best)


def normalize_company(value: str) -> str:
    return " ".join(fold(value).split())
