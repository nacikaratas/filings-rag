from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from filings_rag.application.errors import EmbeddingMismatch
from filings_rag.application.ports import AnswerWriter, Embedder, FilingRepository, Reranker, SearchRequest
from filings_rag.domain.grounding import CitationReport, ExtractiveWriter, Passage, check_citations
from filings_rag.domain.retrieval import Hit, SearchFilters, SearchMode
from filings_rag.domain.text import detect_language

MODES: tuple[SearchMode, ...] = ("lexical", "vector", "hybrid")


@dataclass(frozen=True)
class AskOptions:
    filters: SearchFilters = field(default_factory=SearchFilters)
    mode: SearchMode = "hybrid"
    top_k: int = 5  # passages handed to the writer
    candidates: int = 30  # fused candidates handed to the reranker
    rerank: bool = True


@dataclass
class AnswerResult:
    answer_id: int | None
    question: str
    language: str
    answer: str
    writer: str
    grounded: bool
    abstained: bool
    problems: list[str]
    passages: list[Passage]
    cited_markers: list[int]
    timings_ms: dict[str, float]


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


class SearchFilings:
    def __init__(self, embedder: Embedder, repo: FilingRepository, ef_search: int = 80) -> None:
        self.embedder = embedder
        self.repo = repo
        self.ef_search = ef_search
        self._checked_models = False

    def search(
        self, text: str, filters: SearchFilters, mode: SearchMode = "hybrid", limit: int = 10, candidates: int = 40
    ) -> list[Hit]:
        vector = None
        if mode != "lexical":
            self._ensure_same_model()
            vector = self.embedder.embed([text])[0]
        return self.repo.search(
            SearchRequest(mode, text, vector, filters, limit, max(candidates, limit), self.ef_search)
        )

    def compare(self, text: str, filters: SearchFilters, limit: int = 10) -> dict[str, list[Hit]]:
        return {mode: self.search(text, filters, mode, limit) for mode in MODES}

    def _ensure_same_model(self) -> None:
        if self._checked_models:
            return
        models = self.repo.corpus_embedding_models()
        foreign = [m for m in models if m != self.embedder.name]
        if foreign:
            raise EmbeddingMismatch(
                f"corpus embedded with {foreign}, but the configured embedder is {self.embedder.name!r}: "
                "re-ingest the corpus with the configured embedder (e.g. docker compose down -v)"
            )
        self._checked_models = bool(models)


class AskQuestion:
    def __init__(
        self,
        search: SearchFilings,
        reranker: Reranker,
        writer: AnswerWriter,
        repo: FilingRepository,
        fallback: AnswerWriter | None = None,
    ) -> None:
        self.searcher = search
        self.reranker = reranker
        self.writer = writer
        self.repo = repo
        # When the main writer (an LLM) produces an answer that fails the grounding check, the extractive writer
        # answers instead and the failure is reported: an ungrounded answer is never shown as if it were fine.
        self.fallback = fallback or ExtractiveWriter()

    def ask(self, question: str, options: AskOptions | None = None, *, persist: bool = True) -> AnswerResult:
        options = options or AskOptions()
        timings: dict[str, float] = {}
        language = detect_language(question)

        start = time.perf_counter()
        depth = options.candidates if options.rerank else options.top_k
        hits = self.searcher.search(question, options.filters, options.mode, limit=depth, candidates=max(40, depth))
        timings["retrieve"] = _ms(start)

        start = time.perf_counter()
        if options.rerank:
            hits = self.reranker.rerank(question, hits)
        timings["rerank"] = _ms(start)
        passages = [Passage(i + 1, h) for i, h in enumerate(hits[: options.top_k])]

        start = time.perf_counter()
        text, writer_name, report, problems = self._write(question, passages, language)
        timings["write"] = _ms(start)

        result = AnswerResult(
            answer_id=None,
            question=question,
            language=language,
            answer=text,
            writer=writer_name,
            grounded=report.grounded,
            abstained=report.abstained,
            problems=problems,
            passages=passages,
            cited_markers=list(report.cited_markers),
            timings_ms=timings,
        )
        if persist:
            result.answer_id = self.repo.save_answer(self._record(result, options))
        return result

    def _write(
        self, question: str, passages: list[Passage], language: Any
    ) -> tuple[str, str, CitationReport, list[str]]:
        text = self.writer.write(question, passages, language)
        report = check_citations(text, passages)
        if report.grounded or self.writer.name == self.fallback.name:
            return text, self.writer.name, report, report.problems
        problems = [f"{self.writer.name} answer rejected: {p}" for p in report.problems]
        text = self.fallback.write(question, passages, language)
        report = check_citations(text, passages)
        return text, f"{self.fallback.name} (fallback)", report, problems + report.problems

    def _record(self, result: AnswerResult, options: AskOptions) -> dict[str, Any]:
        cited = set(result.cited_markers)
        return {
            "question": result.question,
            "language": result.language,
            "answer": result.answer,
            "writer": result.writer,
            "grounded": result.grounded,
            "abstained": result.abstained,
            "problems": result.problems,
            "options": {
                "mode": options.mode,
                "top_k": options.top_k,
                "rerank": options.rerank,
                "filters": {k: v for k, v in vars(options.filters).items() if v is not None},
            },
            "timings": result.timings_ms,
            "citations": [
                {"marker": p.marker, "chunk_id": p.hit.chunk_id, "cited": p.marker in cited} for p in result.passages
            ],
        }
