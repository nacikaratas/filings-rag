# ADR 0003: Every answer passes a citation check; keyless defaults that cannot hallucinate

**Status:** accepted · **Date:** 2026-12-13

## Context

"Answer with sources" is easy to claim and hard to guarantee. An LLM asked to cite can cite the wrong passage, cite a passage that does not exist, or produce a confident number that appears nowhere. In finance a wrong figure with a citation is worse than no answer.

The project also has to run, be tested in CI and be demoed **without any API key** (portfolio constraint: zero budget).

## Decision

1. **A deterministic citation checker** (`domain/grounding.py::check_citations`) runs on every answer, whoever wrote it:
   - every `[n]` must refer to a passage that was actually given to the writer;
   - every sentence must carry at least one marker;
   - every number in a sentence must appear (by digits, so `4.820,5` = `4,820.5`) in one of the passages that sentence cites.
   An abstention ("I could not find…") is grounded by definition. A database CHECK enforces that rule too.
2. **Fallback, not silence**: if the LLM writer's answer fails the check, the extractive writer answers instead and the rejected draft's problems are returned and stored (`answers.problems`). The UI shows a "NOT grounded" badge if anything ever slips through.
3. **Prompt-injection stance**: passages are data. The system prompt says so, and the checker does not care what the passages *said*, only whether the answer's claims are in them.
4. **Keyless defaults**:
   - `ExtractiveWriter` quotes the best-matching sentences or table rows verbatim with their markers. It cannot paraphrase, but it cannot invent either. It abstains unless ≥ 60% of the question's *topic* words (question minus company/year words) appear in a sentence; it never quotes a company the question did not name, and down-weights sentences about another year than the one asked.
   - `HashingEmbedder` (signed feature hashing of word stems + character 4-grams, 768 dims). It bridges morphology and typos, **not** synonyms or translations; the README says so next to the numbers.
   - Real providers are one environment variable away (`EMBEDDER=openai`, `ANSWER_WRITER=openai`, any OpenAI-compatible endpoint: Gemini, Groq, Ollama, OpenAI). The corpus records which embedder produced it, and search refuses to mix models.

## Consequences

- On the 44-question evaluation the extractive writer reaches 77.5% answer accuracy with **100% of answers passing the check** and **100% abstention on the 4 unanswerable questions**. Its failures are honest misses (paraphrases such as "lose to fraud" vs "fraud loss rate", cross-lingual questions): exactly the cases an LLM and a semantic embedding model are for.
- The check is lexical: it cannot verify that a sentence's *meaning* follows from the passage, only its numbers and its pointers. Numeric claims are the ones that matter most in filings; an NLI-based faithfulness judge is on the roadmap.
- The writer heuristics were adjusted once after the first evaluation run (abbreviation-aware sentence splitting, a few missing stopwords, the company and year guards). The remaining failures are listed in the Evaluation tab instead of being tuned away: the set is small and tuning to it would only measure the tuning.
