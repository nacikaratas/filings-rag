"""Answer grounding: numbered passages in, cited answer out, and a checker that refuses to trust either writer.

Every answer, whether written by an LLM or by the offline extractive writer, goes through `check_citations`:
- a marker like [3] must point at a passage that was actually given to the writer,
- every sentence must carry at least one marker,
- every number in a sentence must appear in one of the passages that sentence cites.
An answer that fails is still returned, but flagged `grounded = false` with the reasons, never silently trusted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from filings_rag.domain.retrieval import Hit, asks_for_quantity
from filings_rag.domain.text import Language, content_stems, detect_language, numbers, sentences, years

ABSTAIN = {
    "turkish": "Bu sorunun cevabını verilen belgelerde bulamadım.",
    "english": "I could not find the answer to this question in the provided filings.",
}
_MARKER = re.compile(r"\[(\d+)\]")
_MIN_COVERAGE = 0.6  # share of the question's topic stems a sentence (+ its section) must contain to be quoted
_MAX_SENTENCES = 2
_OTHER_YEAR_PENALTY = 0.7


@dataclass(frozen=True)
class Passage:
    marker: int  # 1-based, as shown to the writer: [1], [2], ...
    hit: Hit


@dataclass(frozen=True)
class CitationReport:
    cited_markers: tuple[int, ...]
    invalid_markers: tuple[int, ...] = ()
    uncited_sentences: tuple[str, ...] = ()
    unsupported_numbers: tuple[str, ...] = ()
    abstained: bool = False

    @property
    def grounded(self) -> bool:
        return self.abstained or (
            bool(self.cited_markers)
            and not (self.invalid_markers or self.uncited_sentences or self.unsupported_numbers)
        )

    @property
    def problems(self) -> list[str]:
        out = [f"marker [{m}] does not refer to a retrieved passage" for m in self.invalid_markers]
        out += [f"sentence without a citation: {s[:80]!r}" for s in self.uncited_sentences]
        out += [f"number {n} is not in the cited passages" for n in self.unsupported_numbers]
        return out


def is_abstention(answer: str) -> bool:
    text = " ".join(answer.split())
    return any(text.startswith(a) for a in ABSTAIN.values())


def check_citations(answer: str, passages: list[Passage]) -> CitationReport:
    if is_abstention(answer):
        return CitationReport(cited_markers=(), abstained=True)
    by_marker = {p.marker: p for p in passages}
    cited: list[int] = []
    invalid: list[int] = []
    uncited: list[str] = []
    unsupported: list[str] = []
    for sentence in _answer_sentences(answer):
        markers = [int(m) for m in _MARKER.findall(sentence)]
        if not markers:
            uncited.append(sentence)
            continue
        valid = [m for m in markers if m in by_marker]
        invalid += [m for m in markers if m not in by_marker]
        cited += [m for m in valid if m not in cited]
        evidence: set[str] = set()
        for m in valid:
            hit = by_marker[m].hit
            evidence |= numbers(f"{hit.section} {hit.content}")
        claim = _MARKER.sub(" ", sentence)
        unsupported += sorted(n for n in numbers(claim) if n not in evidence)
    return CitationReport(
        cited_markers=tuple(cited),
        invalid_markers=tuple(dict.fromkeys(invalid)),
        uncited_sentences=tuple(uncited),
        unsupported_numbers=tuple(dict.fromkeys(unsupported)),
    )


def _answer_sentences(answer: str) -> list[str]:
    # markers trail the sentence they support ("... arttı [2]."); keep them attached to it
    normalized = re.sub(r"\.\s*((?:\[\d+\]\s*)+)", r" \1. ", answer)
    return [s for s in sentences(normalized) if s.strip(" .")]


class ExtractiveWriter:
    """Offline answer writer: quotes the best-matching sentences (or table rows) verbatim, each with its marker.

    It cannot paraphrase, but it cannot hallucinate either, which makes it the honest default without an API key
    and the reference point the LLM writer is evaluated against.
    """

    name = "extractive"

    def write(self, question: str, passages: list[Passage], language: Language | None = None) -> str:
        lang = language or detect_language(question)
        query = set(content_stems(question))
        wants_number = asks_for_quantity(question)
        asked_years = years(question)
        # if the question names a company, never quote another company's filing (a 2023 figure of company A is not
        # an answer about company B's 2023)
        named = {p.hit.company for p in passages if query & set(content_stems(p.hit.company))}
        scored: list[_Candidate] = []
        for p in passages:
            if named and p.hit.company not in named:
                continue
            identity = set(content_stems(f"{p.hit.company} {p.hit.title} {p.hit.fiscal_year}"))
            topic = query - identity  # what is asked, minus who/when (which every passage of the filing matches)
            units = _table_units(p.hit) if p.hit.kind == "table" else sentences(p.hit.content)
            for position, unit in enumerate(units):
                local = set(content_stems(f"{p.hit.section} {unit}"))
                if not query:
                    continue
                coverage = len(query & (local | identity)) / len(query)
                topic_coverage = len(topic & local) / len(topic) if topic else coverage
                if wants_number and not numbers(unit):
                    topic_coverage *= 0.5
                if topic_coverage < _MIN_COVERAGE:
                    continue
                score = (coverage + topic_coverage) / 2
                mentioned = years(unit)
                if asked_years and mentioned and not (mentioned & asked_years):
                    score *= _OTHER_YEAR_PENALTY  # "for 2026 we expect ..." does not answer a question about 2025
                scored.append(_Candidate(score, p.marker, position, p.hit.document_id, unit))
        if not scored:
            return ABSTAIN[lang]
        # best first; earlier passages and earlier sentences win ties because they were ranked higher
        scored.sort(key=lambda c: (-c.score, c.marker, c.position))
        best = scored[0]
        # a second sentence only from the same filing and nearly as good: never stitch two companies or years together
        runners_up = [c for c in scored[1:] if c.document_id == best.document_id and c.score >= best.score - 0.2]
        chosen = [best, *runners_up[: _MAX_SENTENCES - 1]]
        return " ".join(f"{c.text.rstrip('.')} [{c.marker}]." for c in chosen)


@dataclass(frozen=True)
class _Candidate:
    score: float
    marker: int
    position: int
    document_id: int
    text: str


def _table_units(hit: Hit) -> list[str]:
    """Turn a Markdown table chunk back into 'Label: col1 value1; col2 value2' sentences, one per row."""
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in hit.content.splitlines()]
    rows = [r for r in rows if r and not all(set(c) <= {"-", ""} for c in r)]
    if len(rows) < 2:
        return []
    header, body = rows[0], rows[1:]
    units = []
    for row in body:
        cells = [f"{h}: {v}" for h, v in zip(header[1:], row[1:], strict=False) if v]
        units.append(f"{row[0]} — " + "; ".join(cells))
    return units


@dataclass
class AnswerDraft:
    text: str
    writer: str
    passages: list[Passage] = field(default_factory=list)
