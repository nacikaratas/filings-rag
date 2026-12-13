# Database design

PostgreSQL 16 + pgvector (the `pgvector/pgvector:pg16` image ships pgvector 1.0). Migrations are plain SQL in `db/migrations/`, applied in order by a 30-line runner under an advisory lock (`infrastructure/migrate.py`).

## ER diagram

```mermaid
erDiagram
    documents ||--o{ pages : has
    documents ||--o{ chunks : has
    pages ||--o{ chunks : "page_start / page_end (FK)"
    chunks ||--o| extracted_tables : "cells of a table chunk"
    answers ||--o{ answer_passages : "passages shown to the writer"
    chunks ||--o{ answer_passages : "cited (SET NULL on delete)"

    documents {
        bigint id PK
        text slug UK "CHECK ^[a-z0-9-]+$"
        text company
        text title
        smallint fiscal_year "CHECK 1990..2100"
        text doc_type "CHECK annual_report | material_event | other"
        regconfig language "CHECK english | turkish"
        char64 sha256 UK "idempotent ingestion"
        bytea pdf "original bytes: page rendering"
        text embedding_model "search refuses mixed models"
    }
    pages {
        bigint document_id PK
        int page_no PK
        real width
        real height
        text text
    }
    chunks {
        bigint id PK
        bigint document_id FK
        int ordinal "UNIQUE (document_id, ordinal)"
        text kind "CHECK text | table"
        text section
        text header "contextual header"
        text content
        int page_start
        int page_end "CHECK >= page_start"
        jsonb regions "highlight boxes, one per page"
        regconfig ts_config
        tsvector tsv "GENERATED ALWAYS (header B + content A)"
        vector768 embedding
    }
    extracted_tables {
        bigint chunk_id PK
        jsonb rows "CHECK array, >= 2 rows"
    }
    answers {
        bigint id PK
        text question
        text answer
        text writer
        bool grounded "CHECK NOT abstained OR grounded"
        bool abstained
        jsonb problems
        jsonb options
        jsonb timings
    }
    answer_passages {
        bigint answer_id PK
        smallint marker PK
        bigint chunk_id FK
        bool cited
    }
    eval_runs {
        bigint id PK
        jsonb config
        jsonb summary
        jsonb items
    }
```

## Rules the database enforces

| Rule | How |
|---|---|
| A filing is stored once, re-uploads are no-ops | `UNIQUE (sha256)` + `INSERT … ON CONFLICT (sha256) DO NOTHING`; the 8-thread upload test gets exactly one `created` |
| A citation always points at a real page | two composite FKs `(document_id, page_start)` and `(document_id, page_end)` → `pages` |
| The full-text index can never drift from the text | `tsv` is a `GENERATED ALWAYS … STORED` column, built with the filing's own text-search configuration (Turkish or English stemming); writing to it is an error |
| Only supported languages, doc types, years, slugs | `CHECK` constraints on `documents` |
| An abstention is grounded | `CHECK (NOT abstained OR grounded)` on `answers` |
| The answer log is an audit trail | `BEFORE UPDATE` triggers on `answers` and `answer_passages` raise `restrict_violation` |
| Deleting a filing removes its chunks but keeps the answer log | `ON DELETE CASCADE` down the document tree, `ON DELETE SET NULL` from `answer_passages.chunk_id` |

## Indexes and why

| Index | Serves | Why this one |
|---|---|---|
| `chunks_tsv_idx` GIN (`tsv`) | full-text arm `tsv @@ or_tsquery(…)` | GIN is the inverted index for tsvector; 5.6 MB at 19k chunks |
| `chunks_embedding_hnsw_idx` HNSW (`embedding vector_cosine_ops`) `m = 16, ef_construction = 64` | vector arm `ORDER BY embedding <=> $q LIMIT n` | HNSW over IVFFlat: no training step, good recall without re-indexing as filings arrive. Parameters from the benchmark below |
| `chunks_document_pages_idx` (`document_id, page_start, page_end`) | FK lookups, "chunks on page N", filtered vector search | with a selective document filter the planner uses this and sorts the few rows exactly, which beats HNSW |
| `documents_company_year_idx` (`lower(company), fiscal_year`) | the `allowed` filter CTE | case-insensitive company filter |
| `answers_ungrounded_idx` partial `WHERE NOT grounded` | "show the answers that failed the check" | stays tiny because almost every row is grounded |

`hnsw.ef_search` is set per query (`SET LOCAL`, default 80, never below the candidate depth) and `hnsw.iterative_scan = relaxed_order`, so filtered vector queries do not come back short.

## Finding 1: the CTEs hid the plan (100.7 ms → 31.9 ms)

The demo corpus has 48 chunks, where PostgreSQL rightly ignores every index, so plans were measured on an inflated copy: the 5 filings plus 400 synthetic copies each (other company names and years, vectors with noise), **19,248 chunks**. The tool is `api/tools/explain_report.py`; full output in [`explain-hybrid.txt`](explain-hybrid.txt).

The first version of the hybrid query took **100.7 ms**. Two things were wrong, both caused by CTE materialization:

- `allowed` (the filter) is referenced by both arms, so PostgreSQL **materialized** it. The vector arm then became `Seq Scan on chunks` + sort over all 19,248 embeddings: the HNSW index was not used at all, although the vector-only query (where `allowed` is referenced once and inlined) used it.
- the question's tsquery was computed in its own CTE, so the planner saw a value from a CTE scan instead of a constant: no selectivity estimate for `tsv @@ …`.

Fix: `NOT MATERIALIZED` on both CTEs. The vector arm went back to `Index Scan using chunks_embedding_hnsw_idx` (40 rows, 1.3 ms) and the hybrid query to **31.9 ms**.

## Finding 2: default planner costs preferred a sequential scan (35 ms → 14.7 ms)

The lexical arm still read every chunk: `Seq Scan on chunks … Rows Removed by Filter: 18045`. With `enable_seqscan = off` the GIN plan was more than twice as fast (13.6 ms vs 33 ms). The planner's estimate was 4,244 matches (actual 1,203) and, with the default `random_page_cost = 4` (a spinning-disk assumption), a bitmap heap scan over that many rows looked more expensive than reading the table.

Migration `0002_planner_costs.sql` sets `random_page_cost = 1.1` for the database (the usual value for SSD storage; it applies to every new session, Testcontainers included, and a test asserts it). Same query afterwards:

```
Limit  (actual time=14.627..14.634 rows=10)
  CTE vec
    ->  Index Scan using chunks_embedding_hnsw_idx on chunks c_2  (actual time=1.240..1.276 rows=40)
  ->  Hash Full Join  (actual time=14.331..14.358 rows=74)                       -- RRF: lexical ⟗ vector
        ->  WindowAgg … CTE Scan on vec  (rows=40)                                -- vector ranks
        ->  Limit (rows=40) -> WindowAgg (rows=1203)                              -- lexical ranks
              ->  Hash Join  (actual time=0.950..12.077 rows=1203)
                    ->  Bitmap Heap Scan on chunks c_1  (actual time=0.391..1.431 rows=1203)
                          ->  Bitmap Index Scan on chunks_tsv_idx  (actual time=0.307..0.307 rows=1203)
Execution Time: 14.715 ms
```

| Query (19,248 chunks) | Before | `NOT MATERIALIZED` | + `random_page_cost = 1.1` |
|---|---|---|---|
| hybrid, no filter | 100.7 ms | 31.9 ms | **14.7 ms** |
| lexical arm only | 31.9 ms | 33.4 ms | **12.8 ms** |
| vector arm only | 1.3 ms | 1.2 ms | 1.2–2.5 ms |
| hybrid, company filter | 0.4 ms | 0.4 ms | 0.4 ms |

What is left: ~10 ms of the 14.7 ms is `ts_rank_cd` over the 1,203 chunks the OR-query matches. Ranking needs every match, and the inflated corpus is 400 copies of the same text, so this query is a worst case. A BM25 index that does top-k inside the index (ParadeDB `pg_search`) is the next step (roadmap).

## HNSW tuning benchmark

`api/tools/bench_hnsw.py`: 20,000 clustered synthetic 768-d vectors, 100 queries, recall@10 against an exact scan (raw output in [`hnsw-benchmark.txt`](hnsw-benchmark.txt)). Exact scan: **57.7 ms** per query.

| m | ef_construction | build | ef_search | recall@10 | mean latency |
|---|---|---|---|---|---|
| 8 | 32 | 4.1 s | 40 | 0.772 | 1.90 ms |
| 8 | 32 | 4.1 s | 80 | 0.899 | 2.12 ms |
| 8 | 32 | 4.1 s | 320 | 0.958 | 2.54 ms |
| **16** | **64** | **8.0 s** | 40 | 0.964 | 1.98 ms |
| **16** | **64** | **8.0 s** | **80** | **1.000** | **2.21 ms** |
| 32 | 128 | 21.5 s | 20 | 0.986 | 2.08 ms |
| 32 | 128 | 21.5 s | 40 | 1.000 | 2.24 ms |

`m = 16, ef_construction = 64, ef_search = 80` reaches full recall at ~2.2 ms, **26× faster than the exact scan**, with half the build time of `m = 32`. `m = 8` never reaches full recall here, even at `ef_search = 320`. Index size was ~78 MB for every `m`: at 768 dimensions the stored vectors (3 KB each) dominate, not the neighbor lists.

Filtered queries (`WHERE grp = ?`, ~2% of rows, `ef_search = 40`):

| `hnsw.iterative_scan` | rows returned (LIMIT 10) | recall@10 |
|---|---|---|
| off | 9.7 | 0.967 |
| relaxed_order | 10.0 | 1.000 |
| strict_order | 10.0 | 1.000 |

The integration test `test_hnsw_iterative_scan_keeps_filtered_queries_from_coming_back_short` shows the effect more sharply: 3,000 random vectors, a 10% filter, `ef_search = 20`: the plain scan returns fewer than 20 rows, the iterative scan exactly 20. (The test hides the btree index with `document_id + 0`: with it, the planner filters first and sorts 300 rows exactly, which is the better plan for a selective filter.)
