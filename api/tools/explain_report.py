"""EXPLAIN (ANALYZE, BUFFERS) of the production search SQL on an inflated corpus.

The demo corpus has 48 chunks, where PostgreSQL rightly ignores every index. To show the plans the indexes exist for,
this script ingests the corpus into a scratch database, then adds 400 synthetic copies of every filing (other
company names and years, vectors with noise) for ~19k chunks, and explains the real `_search_sql` statements.

Usage:  python tools/explain_report.py --dsn postgresql://postgres:postgres@localhost:5436/postgres > ../docs/explain-hybrid.txt
"""

from __future__ import annotations

import argparse
import random
import re
from typing import Any

import psycopg

from filings_rag.composition import build, ingest_corpus
from filings_rag.config import Settings
from filings_rag.domain.retrieval import RRF_K
from filings_rag.infrastructure.embedders import HashingEmbedder
from filings_rag.infrastructure.migrate import migrate
from filings_rag.infrastructure.pg import _search_sql, vector_literal

COPIES = 400


def inflate(dsn: str) -> None:
    rng = random.Random(3)
    with psycopg.connect(dsn, autocommit=True) as conn:
        docs = conn.execute(
            "SELECT id, slug, company, title, doc_type, language::text, page_count FROM documents ORDER BY id"
        ).fetchall()
        for doc_id, slug, company, title, doc_type, language, pages in docs:
            chunks = conn.execute(
                """SELECT ordinal, kind, section, header, content, page_start, page_end, regions::text, token_count,
                          embedding::text FROM chunks WHERE document_id = %s""",
                (doc_id,),
            ).fetchall()
            page_rows = conn.execute(
                "SELECT page_no, width, height, text FROM pages WHERE document_id = %s", (doc_id,)
            ).fetchall()
            for copy_no in range(1, COPIES + 1):
                new_id = conn.execute(
                    """INSERT INTO documents (slug, company, title, fiscal_year, doc_type, language, sha256, pdf,
                                              page_count, embedding_model)
                       VALUES (%s, %s, %s, %s, %s, %s::regconfig, md5(%s) || md5(%s), '\\x00', %s, 'hashing-v1')
                       RETURNING id""",
                    (
                        f"{slug}-copy-{copy_no}",
                        f"{company} Copy {copy_no}",
                        title,
                        1995 + copy_no % 30,
                        doc_type,
                        language,
                        f"{slug}{copy_no}a",
                        f"{slug}{copy_no}b",
                        pages,
                    ),
                ).fetchone()
                assert new_id is not None
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO pages VALUES (%s, %s, %s, %s, %s)", [(new_id[0], *p) for p in page_rows]
                    )
                    with cur.copy(
                        "COPY chunks (document_id, ordinal, kind, section, header, content, page_start, page_end, regions,"
                        " token_count, ts_config, embedding) FROM STDIN"
                    ) as copy:
                        for ordinal, kind, section, header, content, ps, pe, regions, tokens, emb in chunks:
                            noisy = [float(x) + rng.gauss(0, 0.02) for x in emb.strip("[]").split(",")]
                            copy.write_row(
                                (
                                    new_id[0],
                                    ordinal,
                                    kind,
                                    section,
                                    header,
                                    content,
                                    ps,
                                    pe,
                                    regions,
                                    tokens,
                                    language,
                                    vector_literal(noisy),
                                )
                            )
        conn.execute("VACUUM ANALYZE")


def explain(dsn: str, title: str, mode: Any, text: str, *, default_costs: bool = False, **filters: Any) -> None:
    params = {
        "text": text,
        "vector": vector_literal(HashingEmbedder().embed([text])[0]),
        "company": filters.get("company"),
        "fiscal_year": filters.get("fiscal_year"),
        "language": filters.get("language"),
        "document_id": None,
        "candidates": 40,
        "limit": 10,
        "rrf_k": RRF_K,
    }
    with psycopg.connect(dsn) as conn, conn.transaction():
        conn.execute("SET LOCAL hnsw.ef_search = 80")
        conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        if default_costs:
            conn.execute("SET LOCAL random_page_cost = 4")  # PostgreSQL's default, to show the plan before 0002
        conn.execute(_search_sql(mode), params)  # warm the cache
        plan = conn.execute("EXPLAIN (ANALYZE, BUFFERS) " + _search_sql(mode), params).fetchall()
    print(f"\n=== {title} ===\nquery: {text!r} filters: {filters or 'none'}\n")
    text_plan = "\n".join(r[0] for r in plan)
    print(re.sub(r"'\[[^\]]{200,}\]'::vector", "'[...768 dims...]'::vector", text_plan))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dsn", default="postgresql://postgres:postgres@localhost:5436/postgres")
    args = parser.parse_args()
    with psycopg.connect(args.dsn, autocommit=True) as admin:
        admin.execute("DROP DATABASE IF EXISTS explain_demo")
        admin.execute("CREATE DATABASE explain_demo")
    dsn = args.dsn.rsplit("/", 1)[0] + "/explain_demo"
    migrate(dsn)
    container = build(Settings(database_url=dsn))
    ingest_corpus(container, Settings().corpus_dir)
    container.repo.close()
    inflate(dsn)
    with psycopg.connect(dsn) as conn:
        row = conn.execute(
            "SELECT count(*), pg_size_pretty(pg_relation_size('chunks_embedding_hnsw_idx')),"
            " pg_size_pretty(pg_relation_size('chunks_tsv_idx')) FROM chunks"
        ).fetchone()
    assert row is not None
    print(f"chunks: {row[0]:,} · HNSW index {row[1]} · GIN index {row[2]}")
    explain(
        dsn,
        "BEFORE migration 0002: hybrid with random_page_cost = 4",
        "hybrid",
        "fraud loss rate basis points",
        default_costs=True,
    )
    explain(dsn, "lexical arm only", "lexical", "fraud loss rate basis points")
    explain(dsn, "vector arm only", "vector", "fraud loss rate basis points")
    explain(dsn, "hybrid (both arms + RRF in one statement)", "hybrid", "fraud loss rate basis points")
    explain(dsn, "hybrid with a company filter", "hybrid", "net revenue", company="Harborlight Payments Ltd")
    with psycopg.connect(args.dsn, autocommit=True) as admin:
        admin.execute("DROP DATABASE explain_demo WITH (FORCE)")


if __name__ == "__main__":
    main()
