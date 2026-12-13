"""PostgreSQL adapter (psycopg 3). The interesting part is `_search_sql`: both retrieval arms and their fusion run
as ONE statement, so a hybrid query is one round trip and the filters are applied identically to both arms."""

from __future__ import annotations

from typing import Any

import psycopg
from psycopg.rows import DictRow, dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from filings_rag.application.errors import Conflict, NotFound
from filings_rag.application.ports import NewFiling, SearchRequest, StoredDocument
from filings_rag.domain.documents import Box
from filings_rag.domain.retrieval import RRF_K, Hit, SearchMode
from filings_rag.domain.text import count_tokens

_DOC_COLUMNS = """
    d.id, d.slug, d.company, d.title, d.fiscal_year, d.doc_type, d.language::text AS language, d.page_count,
    d.sha256, d.embedding_model, d.ingested_at::text AS ingested_at,
    (SELECT count(*) FROM chunks c WHERE c.document_id = d.id) AS chunk_count,
    (SELECT count(*) FROM chunks c WHERE c.document_id = d.id AND c.kind = 'table') AS table_count
"""

_FILTERS = """
    SELECT d.id FROM documents d
     WHERE (%(company)s::text IS NULL OR lower(d.company) = lower(%(company)s))
       AND (%(fiscal_year)s::int IS NULL OR d.fiscal_year = %(fiscal_year)s)
       AND (%(language)s::text IS NULL OR d.language::text = %(language)s)
       AND (%(document_id)s::bigint IS NULL OR d.id = %(document_id)s)
"""

# Full-text arm. The question is turned into an OR-query in BOTH configurations, because a question's language
# does not have to match the filing's; each chunk's tsvector was built with its own filing's configuration.
_LEXICAL = """
lex AS (
    SELECT c.id, ts_rank_cd(c.tsv, q.tsq, 1) AS score,
           row_number() OVER (ORDER BY ts_rank_cd(c.tsv, q.tsq, 1) DESC, c.id) AS rnk
      FROM chunks c, q
     WHERE c.tsv @@ q.tsq AND c.document_id IN (SELECT id FROM allowed)
     ORDER BY rnk
     LIMIT %(candidates)s
)"""

# Vector arm. MATERIALIZED + re-ranking by exact distance afterwards is what pgvector recommends with iterative
# index scans in relaxed order: the index may return rows slightly out of order, the row_number below fixes that.
_VECTOR = """
vec AS MATERIALIZED (
    SELECT c.id, c.embedding <=> %(vector)s::vector AS dist
      FROM chunks c
     WHERE c.document_id IN (SELECT id FROM allowed)
     ORDER BY dist
     LIMIT %(candidates)s
),
vec_ranked AS (
    SELECT id, dist, row_number() OVER (ORDER BY dist, id) AS rnk FROM vec
)"""

_FUSED = {
    "lexical": """
fused AS (
    SELECT id, rnk AS lexical_rank, score AS lexical_score, NULL::bigint AS vector_rank, NULL::float8 AS dist,
           1.0::float8 / (%(rrf_k)s + rnk) AS rrf
      FROM lex
)""",
    "vector": """
fused AS (
    SELECT id, NULL::bigint AS lexical_rank, NULL::float4 AS lexical_score, rnk AS vector_rank, dist,
           1.0::float8 / (%(rrf_k)s + rnk) AS rrf
      FROM vec_ranked
)""",
    # Reciprocal Rank Fusion: score = 1/(k + rank_lexical) + 1/(k + rank_vector); a missing arm contributes 0.
    "hybrid": """
fused AS (
    SELECT coalesce(l.id, v.id) AS id, l.rnk AS lexical_rank, l.score AS lexical_score,
           v.rnk AS vector_rank, v.dist,
           coalesce(1.0::float8 / (%(rrf_k)s + l.rnk), 0) + coalesce(1.0::float8 / (%(rrf_k)s + v.rnk), 0) AS rrf
      FROM lex l
      FULL OUTER JOIN vec_ranked v ON v.id = l.id
)""",
}


def _search_sql(mode: SearchMode) -> str:
    # NOT MATERIALIZED matters (found with EXPLAIN on 19k chunks, docs/database.md): a CTE referenced twice is
    # materialized by default, which hides the filter from the vector arm (HNSW lost to a seq scan, 100 ms) and the
    # constant tsquery from the planner (no selectivity estimate, so the GIN index was never chosen).
    ctes = ["q AS NOT MATERIALIZED (SELECT or_tsquery('english', %(text)s) || or_tsquery('turkish', %(text)s) AS tsq)"]
    ctes.append(f"allowed AS NOT MATERIALIZED ({_FILTERS})")
    if mode in ("lexical", "hybrid"):
        ctes.append(_LEXICAL)
    if mode in ("vector", "hybrid"):
        ctes.append(_VECTOR)
    ctes.append(_FUSED[mode])
    return (
        "WITH "
        + ",\n".join(ctes)
        + """
SELECT c.id AS chunk_id, c.document_id, d.company, d.title, d.fiscal_year, c.section, c.kind, c.content,
       c.page_start, c.page_end, c.regions, f.lexical_rank, f.lexical_score, f.vector_rank, f.dist, f.rrf
  FROM fused f
  JOIN chunks c ON c.id = f.id
  JOIN documents d ON d.id = c.document_id
 ORDER BY f.rrf DESC, f.id
 LIMIT %(limit)s"""
    )


def vector_literal(values: list[float]) -> str:
    return "[" + ",".join(f"{v:.6g}" for v in values) + "]"


def _regions(boxes: list[Box]) -> list[dict[str, float]]:
    return [
        {
            "page": b.page,
            "x0": round(b.x0, 2),
            "top": round(b.top, 2),
            "x1": round(b.x1, 2),
            "bottom": round(b.bottom, 2),
        }
        for b in boxes
    ]


class PgRepository:
    def __init__(self, dsn: str, min_size: int = 1, max_size: int = 8) -> None:
        self.pool: ConnectionPool[psycopg.Connection[DictRow]] = ConnectionPool(
            dsn,
            min_size=min_size,
            max_size=max_size,
            connection_class=psycopg.Connection[DictRow],
            kwargs={"row_factory": dict_row},
            open=True,
        )

    def close(self) -> None:
        self.pool.close()

    # ---------------------------------------------------------------- ingestion
    def find_by_sha(self, sha256: str) -> StoredDocument | None:
        with self.pool.connection() as conn:
            row = conn.execute(f"SELECT {_DOC_COLUMNS} FROM documents d WHERE d.sha256 = %s", (sha256,)).fetchone()
        return StoredDocument(**row) if row else None

    def save_filing(self, filing: NewFiling) -> tuple[int, bool]:
        try:
            return self._insert_filing(filing)
        except psycopg.errors.UniqueViolation as exc:
            # Two uploads of the same bytes AND slug can collide on the slug index before ON CONFLICT (sha256) gets
            # to decide (found by the 8-thread test). Once the winner has committed, the loser sees its row.
            existing = self.find_by_sha(filing.sha256)
            if existing is not None:
                return existing.id, False
            raise Conflict(f"a different filing already uses the slug {filing.slug!r}") from exc

    def _insert_filing(self, filing: NewFiling) -> tuple[int, bool]:
        meta = filing.meta
        with self.pool.connection() as conn, conn.transaction():
            row = conn.execute(
                """INSERT INTO documents (slug, company, title, fiscal_year, doc_type, language, sha256, pdf,
                                          page_count, embedding_model)
                   VALUES (%s, %s, %s, %s, %s, %s::regconfig, %s, %s, %s, %s)
                   ON CONFLICT (sha256) DO NOTHING
                   RETURNING id""",
                (
                    filing.slug,
                    meta.company,
                    meta.title,
                    meta.fiscal_year,
                    meta.doc_type,
                    meta.language,
                    filing.sha256,
                    filing.data,
                    len(filing.document.pages),
                    filing.embedding_model,
                ),
            ).fetchone()
            if row is None:  # same bytes were ingested concurrently; the other transaction won
                existing = conn.execute("SELECT id FROM documents WHERE sha256 = %s", (filing.sha256,)).fetchone()
                assert existing is not None
                return int(existing["id"]), False
            document_id = int(row["id"])
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO pages (document_id, page_no, width, height, text) VALUES (%s, %s, %s, %s, %s)",
                    [(document_id, p.number, p.width, p.height, p.text) for p in filing.document.pages],
                )
                cur.executemany(
                    """INSERT INTO chunks (document_id, ordinal, kind, section, header, content, page_start, page_end,
                                           regions, token_count, ts_config, embedding)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::regconfig, %s::vector)""",
                    [
                        (
                            document_id,
                            c.ordinal,
                            c.kind,
                            c.section,
                            c.header,
                            c.content,
                            c.page_start,
                            c.page_end,
                            Jsonb(_regions(c.regions)),
                            max(1, count_tokens(c.content)),
                            meta.language,
                            vector_literal(vec),
                        )
                        for c, vec in zip(filing.chunks, filing.embeddings, strict=True)
                    ],
                )
            ids = {
                r["ordinal"]: r["id"]
                for r in conn.execute("SELECT id, ordinal FROM chunks WHERE document_id = %s", (document_id,))
            }
            tables = [(ids[c.ordinal], Jsonb([list(r) for r in c.table_rows])) for c in filing.chunks if c.table_rows]
            if tables:
                with conn.cursor() as cur:
                    cur.executemany("INSERT INTO extracted_tables (chunk_id, rows) VALUES (%s, %s)", tables)
            return document_id, True

    def corpus_embedding_models(self) -> list[str]:
        with self.pool.connection() as conn:
            return [r["embedding_model"] for r in conn.execute("SELECT DISTINCT embedding_model FROM documents")]

    # ---------------------------------------------------------------- retrieval
    def search(self, request: SearchRequest) -> list[Hit]:
        f = request.filters
        params: dict[str, Any] = {
            "text": request.text,
            "vector": vector_literal(request.vector) if request.vector is not None else None,
            "company": f.company,
            "fiscal_year": f.fiscal_year,
            "language": f.language,
            "document_id": f.document_id,
            "candidates": request.candidates,
            "limit": request.limit,
            "rrf_k": RRF_K,
        }
        with self.pool.connection() as conn, conn.transaction():
            if request.mode != "lexical":
                # ef_search below the candidate depth would cap the arm; iterative scans keep filtered queries
                # from returning fewer rows than asked for (pgvector >= 0.8)
                conn.execute(
                    "SELECT set_config('hnsw.ef_search', %s, true), set_config('hnsw.iterative_scan', 'relaxed_order', true)",
                    (str(max(request.ef_search, request.candidates)),),
                )
            rows = conn.execute(_search_sql(request.mode), params).fetchall()
        return [
            Hit(
                chunk_id=r["chunk_id"],
                document_id=r["document_id"],
                company=r["company"],
                title=r["title"],
                fiscal_year=r["fiscal_year"],
                section=r["section"],
                kind=r["kind"],
                content=r["content"],
                page_start=r["page_start"],
                page_end=r["page_end"],
                lexical_rank=r["lexical_rank"],
                vector_rank=r["vector_rank"],
                lexical_score=float(r["lexical_score"]) if r["lexical_score"] is not None else None,
                vector_distance=float(r["dist"]) if r["dist"] is not None else None,
                rrf_score=float(r["rrf"]),
                regions=tuple(r["regions"]),
            )
            for r in rows
        ]

    # ---------------------------------------------------------------- documents
    def list_documents(self) -> list[StoredDocument]:
        with self.pool.connection() as conn:
            rows = conn.execute(
                f"SELECT {_DOC_COLUMNS} FROM documents d ORDER BY d.company, d.fiscal_year DESC"
            ).fetchall()
        return [StoredDocument(**r) for r in rows]

    def get_document(self, document_id: int) -> StoredDocument:
        with self.pool.connection() as conn:
            row = conn.execute(f"SELECT {_DOC_COLUMNS} FROM documents d WHERE d.id = %s", (document_id,)).fetchone()
        if row is None:
            raise NotFound(f"document {document_id} not found")
        return StoredDocument(**row)

    def document_pdf(self, document_id: int) -> bytes:
        with self.pool.connection() as conn:
            row = conn.execute("SELECT pdf FROM documents WHERE id = %s", (document_id,)).fetchone()
        if row is None:
            raise NotFound(f"document {document_id} not found")
        return bytes(row["pdf"])

    def page_view(self, document_id: int, page: int) -> dict[str, Any]:
        with self.pool.connection() as conn:
            row = conn.execute(
                "SELECT page_no, width, height, text FROM pages WHERE document_id = %s AND page_no = %s",
                (document_id, page),
            ).fetchone()
            if row is None:
                raise NotFound(f"page {page} of document {document_id} not found")
            chunks = conn.execute(
                """SELECT c.id, c.ordinal, c.kind, c.section, c.content, c.page_start, c.page_end,
                          (SELECT coalesce(jsonb_agg(r), '[]') FROM jsonb_array_elements(c.regions) r
                            WHERE (r->>'page')::int = %(page)s) AS regions
                     FROM chunks c
                    WHERE c.document_id = %(doc)s AND %(page)s BETWEEN c.page_start AND c.page_end
                    ORDER BY c.ordinal""",
                {"doc": document_id, "page": page},
            ).fetchall()
        return {**row, "chunks": chunks}

    def document_tables(self, document_id: int) -> list[dict[str, Any]]:
        with self.pool.connection() as conn:
            return conn.execute(
                """SELECT c.id AS chunk_id, c.section, c.page_start AS page, t.rows
                     FROM extracted_tables t JOIN chunks c ON c.id = t.chunk_id
                    WHERE c.document_id = %s ORDER BY c.ordinal""",
                (document_id,),
            ).fetchall()

    # ---------------------------------------------------------------- answers and evaluation
    def save_answer(self, record: dict[str, Any]) -> int:
        with self.pool.connection() as conn, conn.transaction():
            row = conn.execute(
                """INSERT INTO answers (question, language, answer, writer, grounded, abstained, problems, options, timings)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                (
                    record["question"],
                    record["language"],
                    record["answer"],
                    record["writer"],
                    record["grounded"],
                    record["abstained"],
                    Jsonb(record["problems"]),
                    Jsonb(record["options"]),
                    Jsonb(record["timings"]),
                ),
            ).fetchone()
            assert row is not None
            answer_id = int(row["id"])
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO answer_passages (answer_id, marker, chunk_id, cited) VALUES (%s, %s, %s, %s)",
                    [(answer_id, c["marker"], c["chunk_id"], c["cited"]) for c in record["citations"]],
                )
            return answer_id

    def recent_answers(self, limit: int) -> list[dict[str, Any]]:
        with self.pool.connection() as conn:
            return conn.execute(
                """SELECT a.id, a.question, a.answer, a.writer, a.grounded, a.abstained, a.problems,
                          a.timings, a.created_at::text AS created_at,
                          (SELECT count(*) FROM answer_passages p WHERE p.answer_id = a.id AND p.cited) AS cited
                     FROM answers a ORDER BY a.created_at DESC, a.id DESC LIMIT %s""",
                (limit,),
            ).fetchall()

    def save_eval_run(self, config: dict[str, Any], summary: dict[str, Any], items: list[dict[str, Any]]) -> int:
        with self.pool.connection() as conn:
            row = conn.execute(
                "INSERT INTO eval_runs (config, summary, items) VALUES (%s, %s, %s) RETURNING id",
                (Jsonb(config), Jsonb(summary), Jsonb(items)),
            ).fetchone()
        assert row is not None
        return int(row["id"])

    def latest_eval_run(self) -> dict[str, Any] | None:
        with self.pool.connection() as conn:
            return conn.execute(
                "SELECT id, config, summary, items, created_at::text AS created_at FROM eval_runs ORDER BY id DESC LIMIT 1"
            ).fetchone()

    def stats(self) -> dict[str, Any]:
        with self.pool.connection() as conn:
            row = conn.execute(
                """SELECT (SELECT count(*) FROM documents) AS documents,
                          (SELECT count(*) FROM pages) AS pages,
                          (SELECT count(*) FROM chunks) AS chunks,
                          (SELECT count(*) FROM extracted_tables) AS tables,
                          (SELECT count(*) FROM answers) AS answers,
                          (SELECT count(*) FROM answers WHERE NOT grounded) AS ungrounded_answers,
                          pg_size_pretty(pg_relation_size('chunks_embedding_hnsw_idx')) AS hnsw_index_size,
                          pg_size_pretty(pg_relation_size('chunks_tsv_idx')) AS gin_index_size,
                          (SELECT extversion FROM pg_extension WHERE extname = 'vector') AS pgvector_version"""
            ).fetchone()
        assert row is not None
        return dict(row)
