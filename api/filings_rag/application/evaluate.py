"""Offline evaluation: retrieval recall@k / MRR per retriever, then answer accuracy, grounding and citation precision."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from filings_rag.application.ask import AskOptions, AskQuestion, SearchFilings
from filings_rag.application.ports import FilingRepository, Reranker
from filings_rag.domain.evaluation import EvalQuestion, contains_fact, is_relevant, percentile, summarize
from filings_rag.domain.retrieval import Hit, SearchFilters, SearchMode

CONFIGS: tuple[tuple[str, SearchMode, bool], ...] = (
    ("lexical", "lexical", False),
    ("vector", "vector", False),
    ("hybrid", "hybrid", False),
    ("hybrid+rerank", "hybrid", True),
)
RERANK_DEPTH = 30


def load_questions(path: Path) -> list[tuple[EvalQuestion, SearchFilters]]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        question = EvalQuestion(
            id=raw["id"],
            question=raw["question"],
            language=raw["language"],
            filings=tuple(raw.get("filings", [])),
            facts=tuple(raw.get("facts", [])),
            kind=raw.get("kind", "fact"),
        )
        items.append((question, SearchFilters(**raw.get("filters", {}))))
    return items


@dataclass
class RunEvaluation:
    search: SearchFilings
    reranker: Reranker
    ask: AskQuestion
    repo: FilingRepository
    k: int = 10

    def run(self, questions: list[tuple[EvalQuestion, SearchFilters]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        slugs = {d.id: d.slug for d in self.repo.list_documents()}
        relevance: dict[str, list[list[bool]]] = defaultdict(list)
        by_kind: dict[str, dict[str, list[list[bool]]]] = defaultdict(lambda: defaultdict(list))
        latency: dict[str, list[float]] = defaultdict(list)
        items: list[dict[str, Any]] = []

        for question, filters in questions:
            item: dict[str, Any] = {"id": question.id, "kind": question.kind, "question": question.question}
            if question.answerable:
                for name, mode, rerank in CONFIGS:
                    start = time.perf_counter()
                    hits = self._retrieve(question.question, filters, mode, rerank)
                    latency[name].append((time.perf_counter() - start) * 1000)
                    flags = [
                        is_relevant(f"{h.section} {h.content}", slugs.get(h.document_id, ""), question) for h in hits
                    ]
                    relevance[name].append(flags)
                    by_kind[question.kind][name].append(flags)
                    item[f"rank_{name}"] = flags.index(True) + 1 if True in flags else None
            answer = self.ask.ask(question.question, AskOptions(filters=filters), persist=False)
            cited = [p for p in answer.passages if p.marker in answer.cited_markers]
            if question.answerable:
                correct = all(contains_fact(answer.answer, f) for f in question.facts)
                precise = [
                    is_relevant(f"{p.hit.section} {p.hit.content}", slugs.get(p.hit.document_id, ""), question)
                    for p in cited
                ]
                item["citation_precision"] = mean(precise) if precise else 0.0
            else:
                correct = answer.abstained
            item.update(answer=answer.answer, correct=correct, grounded=answer.grounded, abstained=answer.abstained)
            items.append(item)

        answerable = [i for i in items if "citation_precision" in i]
        unanswerable = [i for i in items if "citation_precision" not in i]
        summary: dict[str, Any] = {
            "questions": len(items),
            "answerable": len(answerable),
            "k": self.k,
            "retrieval": {
                name: {
                    **{f"recall@{k}": v for k, v in summarize(relevance[name]).recall.items()},
                    "mrr": summarize(relevance[name]).mrr,
                    "p50_ms": round(percentile(latency[name], 0.5), 2),
                    "p95_ms": round(percentile(latency[name], 0.95), 2),
                }
                for name, _, _ in CONFIGS
            },
            "recall@5_by_kind": {
                kind: {name: summarize(lists).recall[5] for name, lists in configs.items()}
                for kind, configs in sorted(by_kind.items())
            },
            "answers": {
                "writer": self.ask.writer.name,
                "accuracy": _rate(i["correct"] for i in answerable),
                "grounded_rate": _rate(i["grounded"] for i in items),
                "citation_precision": round(mean(i["citation_precision"] for i in answerable), 4)
                if answerable
                else 0.0,
                "abstention_on_unanswerable": _rate(i["abstained"] for i in unanswerable),
                "false_abstention": _rate(i["abstained"] for i in answerable),
            },
        }
        return summary, items

    def _retrieve(self, text: str, filters: SearchFilters, mode: SearchMode, rerank: bool) -> list[Hit]:
        if not rerank:
            return self.search.search(text, filters, mode, limit=self.k)
        hits = self.search.search(text, filters, mode, limit=RERANK_DEPTH)
        return self.reranker.rerank(text, hits)[: self.k]


def _rate(values: Any) -> float:
    flags = [bool(v) for v in values]
    return round(sum(flags) / len(flags), 4) if flags else 0.0
