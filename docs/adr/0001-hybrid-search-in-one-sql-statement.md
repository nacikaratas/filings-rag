# ADR 0001: Hybrid search in PostgreSQL, fused with RRF in one SQL statement

**Status:** accepted · **Date:** 2026-12-13

## Context

Questions about filings mix two kinds of evidence:

- **exact tokens**: company names, years, figures, Turkish terms of art ("FAVÖK", "kâr payı"), which full-text search handles well and dense vectors blur;
- **wording that differs from the question** ("how fast are authorisations" vs "median authorisation latency fell to 140 ms"), which only a semantic representation can bridge.

Neither retriever alone wins on our evaluation set (see the README): full-text has the better MRR (0.752 vs 0.702) and the vector arm the better recall@5 (95% vs 90%). We need both, and the two lists must be combined.

Options considered:

1. **A search engine next to the database** (Elasticsearch/OpenSearch + a vector DB). That means two more systems to run, data to keep in sync and filters to implement twice, all to search 48 chunks (or 50,000).
2. **Two queries from the application, fused in Python.** Simple, but two round trips, and every filter (company, year, language, document) has to be applied identically in two places.
3. **One SQL statement**: both arms as CTEs, fused with Reciprocal Rank Fusion inside PostgreSQL.

## Decision

Option 3. `infrastructure/pg.py::_search_sql` builds one statement:

```
q        → the question as an OR-tsquery in both the English and Turkish configurations
allowed  → document ids that pass the filters           (NOT MATERIALIZED, see below)
lex      → top-N chunks by ts_rank_cd over the GIN-indexed generated tsvector, with row_number() ranks
vec      → top-N chunks by cosine distance from the HNSW index (MATERIALIZED, then re-ranked exactly)
fused    → FULL OUTER JOIN lex/vec: rrf = 1/(60 + rank_lex) + 1/(60 + rank_vec), a missing arm adds 0
```

Why **RRF** rather than a weighted sum of scores: `ts_rank_cd` and cosine distance live on unrelated scales that shift with the query, so a weighted sum would need per-corpus calibration. RRF only uses ranks, has one constant (k = 60, from Cormack et al., 2009) and is the default fusion in most hybrid systems.

Why **OR-queries**: `plainto_tsquery` ANDs every word, which is right for a search box and wrong for ranking passages against a whole question. `or_tsquery(cfg, text)` is an IMMUTABLE SQL function that ORs the stemmed lexemes. Both configurations are used because a question's language does not have to match the filing's; each chunk's tsvector uses its own filing's configuration.

## Consequences

- One round trip, one place where filters live, and the vector and lexical arms can never disagree about what "company = X, year = 2024" means.
- The same formula exists in Python (`domain/retrieval.py::rrf`); an integration test asserts the SQL and the Python fusion return the same ids **and** the same scores, so the SQL is not a black box.
- **The CTEs must be `NOT MATERIALIZED`** (found with EXPLAIN on 19k chunks, see docs/database.md). A CTE referenced twice is materialized by default; that hid the filter from the vector arm (HNSW replaced by a sequential scan) and the constant tsquery from the planner (no selectivity estimate, GIN never chosen). Hybrid latency went from 100.7 ms to 31.9 ms with this change, then to 14.7 ms with the SSD cost setting (migration 0002).
- `ts_rank_cd` is not BM25: no IDF and no length normalization comparable to Okapi. For this corpus size it is good enough (the lexical arm's recall@10 is 100%). The roadmap item is a BM25 index (ParadeDB `pg_search`) behind the same `lex` CTE.
- The vector arm uses pgvector iterative index scans (`hnsw.iterative_scan = relaxed_order`), so a selective filter cannot make the HNSW scan come back with fewer rows than asked for. `MATERIALIZED` + `row_number() OVER (ORDER BY dist)` restores exact order afterwards, as the pgvector docs recommend.
