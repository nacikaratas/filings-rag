"""PostgreSQL + pgvector integration tests (Testcontainers): schema rules, the one-statement hybrid search,
filters, HNSW iterative scans, concurrency, and the evaluation run end to end."""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import psycopg
import pytest

from filings_rag.application.errors import Conflict
from filings_rag.application.evaluate import load_questions
from filings_rag.composition import Container, ingest_corpus
from filings_rag.domain.documents import FilingMeta
from filings_rag.domain.retrieval import RRF_K, SearchFilters, rrf
from filings_rag.infrastructure.embedders import EMBEDDING_DIM
from filings_rag.infrastructure.migrate import migrate
from filings_rag.infrastructure.pg import vector_literal
from tests.helpers import CORPUS, EVAL_FILE

pytestmark = pytest.mark.integration

Conn = psycopg.Connection[tuple[Any, ...]]


def _scalar(conn: Conn, sql: str, params: Any = None) -> Any:
    row = conn.execute(sql, params).fetchone()
    assert row is not None
    return row[0]


# ---------------------------------------------------------------- ingestion and schema


def test_corpus_is_ingested_once(container: Container) -> None:
    stats = container.repo.stats()
    assert (stats["documents"], stats["pages"], stats["chunks"], stats["tables"]) == (5, 15, 48, 7)
    again = ingest_corpus(container, CORPUS)
    assert not any(r.created for r in again)
    assert container.repo.stats()["chunks"] == 48
    assert stats["pgvector_version"] >= "0.8"


def test_or_tsquery_turns_a_question_into_an_or_of_stemmed_lexemes(conn: Conn) -> None:
    assert _scalar(conn, "SELECT or_tsquery('english', 'What were the net profits?')::text") == "'net' | 'profit'"
    assert _scalar(conn, "SELECT or_tsquery('english', 'the of and')::text") == ""


def test_turkish_configuration_stems_suffixes_in_the_generated_tsvector(conn: Conn) -> None:
    # "hasılatımız" (our revenue) in the 2025 report is found by "hasılat" through the Turkish snowball stemmer
    found = _scalar(
        conn,
        """SELECT count(*) FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE d.slug = 'ledgerline-2025-faaliyet-raporu' AND c.tsv @@ or_tsquery('turkish', 'hasılat')""",
    )
    assert found >= 2


def test_the_tsvector_is_generated_and_cannot_drift_from_the_content(conn: Conn) -> None:
    with pytest.raises(psycopg.errors.GeneratedAlways):
        conn.execute("UPDATE chunks SET tsv = to_tsvector('english', 'x') WHERE id = (SELECT min(id) FROM chunks)")


def test_chunks_must_point_at_existing_pages(conn: Conn) -> None:
    doc = _scalar(conn, "SELECT id FROM documents WHERE slug = 'corvane-logistics-2025-annual-report'")
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        conn.execute(
            """INSERT INTO chunks (document_id, ordinal, kind, section, header, content, page_start, page_end, regions,
                                   token_count, ts_config, embedding)
               VALUES (%s, 999, 'text', 's', 'h', 'c', 1, 9, '[{"page": 1}]', 1, 'english', %s::vector)""",
            (doc, vector_literal([1.0] + [0.0] * (EMBEDDING_DIM - 1))),
        )


@pytest.mark.parametrize(
    ("column", "value", "error"),
    [
        ("slug", "Not A Slug", psycopg.errors.CheckViolation),
        ("fiscal_year", 1850, psycopg.errors.CheckViolation),
        ("language", "german", psycopg.errors.CheckViolation),
        ("sha256", "abc", psycopg.errors.CheckViolation),
    ],
)
def test_document_checks(conn: Conn, column: str, value: Any, error: type[Exception]) -> None:
    row = {
        "slug": "x",
        "company": "c",
        "title": "t",
        "fiscal_year": 2025,
        "doc_type": "other",
        "language": "english",
        "sha256": "0" * 64,
        "pdf": b"%PDF",
        "page_count": 1,
        "embedding_model": "m",
    }
    row[column] = value
    columns = ", ".join(row)
    with pytest.raises(error):
        conn.execute(
            f"INSERT INTO documents ({columns}) VALUES ({', '.join(['%s'] * len(row))})",
            [v if k != "language" else str(v) for k, v in row.items()],
        )


def test_answers_are_append_only_and_abstentions_are_grounded(container: Container, conn: Conn) -> None:
    result = container.ask.ask("What was Harborlight's net revenue in 2025?")
    assert result.answer_id is not None
    with pytest.raises(psycopg.errors.RestrictViolation):
        conn.execute("UPDATE answers SET answer = 'edited' WHERE id = %s", (result.answer_id,))
    with pytest.raises(psycopg.errors.RestrictViolation):
        conn.execute("UPDATE answer_passages SET cited = NOT cited WHERE answer_id = %s", (result.answer_id,))
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute(
            """INSERT INTO answers (question, language, answer, writer, grounded, abstained, options, timings)
               VALUES ('q?', 'english', 'a', 'w', false, true, '{}', '{}')"""
        )
    cited = _scalar(conn, "SELECT count(*) FROM answer_passages WHERE answer_id = %s AND cited", (result.answer_id,))
    assert cited == len(result.cited_markers) >= 1


def test_extracted_tables_keep_cells(container: Container) -> None:
    lodos = next(d for d in container.repo.list_documents() if d.slug.startswith("lodos"))
    (table,) = container.repo.document_tables(lodos.id)
    assert table["rows"][0] == ["Not türü", "Önceki not", "Yeni not", "Görünüm"]
    assert table["rows"][1][2] == "A+(tr)"


def test_page_view_lists_chunks_with_regions_on_that_page(container: Container) -> None:
    doc = next(d for d in container.repo.list_documents() if d.slug == "harborlight-payments-2025-annual-report")
    view = container.repo.page_view(doc.id, 2)
    assert view["width"] > 500 and view["height"] > 800
    assert {c["section"] for c in view["chunks"]} >= {"3. Financial Highlights", "4. Risk Management"}
    assert all(r["page"] == 2 for c in view["chunks"] for r in c["regions"])


# ---------------------------------------------------------------- hybrid search


@pytest.mark.parametrize(
    "query",
    ["Ledgerline 2025 hasılat", "fraud loss rate basis points", "dividend per share", "kredi derecelendirme notu"],
)
def test_one_statement_hybrid_matches_python_rrf_over_both_arms(container: Container, query: str) -> None:
    filters = SearchFilters()
    depth = 40
    lexical = container.search.search(query, filters, "lexical", limit=depth, candidates=depth)
    vector = container.search.search(query, filters, "vector", limit=depth, candidates=depth)
    hybrid = container.search.search(query, filters, "hybrid", limit=10, candidates=depth)
    expected = rrf({"lexical": [h.chunk_id for h in lexical], "vector": [h.chunk_id for h in vector]})[:10]
    assert [h.chunk_id for h in hybrid] == [cid for cid, _ in expected]
    assert [h.rrf_score for h in hybrid] == pytest.approx([score for _, score in expected], abs=1e-12)
    for h in hybrid:
        assert h.lexical_rank is not None or h.vector_rank is not None
        parts = [1 / (RRF_K + r) for r in (h.lexical_rank, h.vector_rank) if r is not None]
        assert h.rrf_score == pytest.approx(sum(parts))


@pytest.mark.parametrize("mode", ["lexical", "vector", "hybrid"])
def test_filters_apply_to_every_arm(container: Container, mode: Any) -> None:
    hits = container.search.search(
        "hasılat net kâr revenue", SearchFilters(company="ledgerline holding a.ş.", fiscal_year=2024), mode, limit=20
    )
    assert hits and all(h.company == "Ledgerline Holding A.Ş." and h.fiscal_year == 2024 for h in hits)
    by_language = container.search.search("revenue", SearchFilters(language="english"), mode, limit=20)
    assert by_language and all(h.company in {"Harborlight Payments Ltd", "Corvane Logistics plc"} for h in by_language)


def test_vector_arm_returns_every_chunk_ranked_by_distance(container: Container) -> None:
    hits = container.search.search("open banking payments", SearchFilters(), "vector", limit=100, candidates=100)
    assert len(hits) == 48
    distances = [h.vector_distance for h in hits]
    assert distances == sorted(distances)  # type: ignore[type-var]


def test_unknown_words_return_no_lexical_hits_but_vector_still_ranks(container: Container) -> None:
    assert container.search.search("zxqv", SearchFilters(), "lexical") == []
    assert len(container.search.search("zxqv", SearchFilters(), "hybrid", limit=5)) == 5


def test_hnsw_iterative_scan_keeps_filtered_queries_from_coming_back_short(pg_url: str) -> None:
    """With a selective filter, a plain HNSW scan visits ef_search candidates and filters afterwards, so it can return
    fewer rows than LIMIT. pgvector 0.8 iterative scans keep walking the graph until LIMIT rows pass the filter."""
    url = pg_url.rsplit("/", 1)[0] + "/iterative"
    with psycopg.connect(pg_url, autocommit=True) as admin:
        admin.execute("DROP DATABASE IF EXISTS iterative")
        admin.execute("CREATE DATABASE iterative")
    migrate(url)
    rng = random.Random(7)
    rows_per_doc, docs = 300, 10
    with psycopg.connect(url, autocommit=True) as conn:
        for d in range(docs):
            doc_id = _scalar(
                conn,
                """INSERT INTO documents (slug, company, title, fiscal_year, doc_type, language, sha256, pdf, page_count,
                                          embedding_model)
                   VALUES (%s, 'c', 't', 2025, 'other', 'english', %s, '\\x00', 1, 'm') RETURNING id""",
                (f"d{d}", f"{d:064x}"),
            )
            conn.execute("INSERT INTO pages VALUES (%s, 1, 595, 842, '')", (doc_id,))
            with (
                conn.cursor() as cur,
                cur.copy(
                    "COPY chunks (document_id, ordinal, kind, section, header, content, page_start, page_end, regions,"
                    " token_count, ts_config, embedding) FROM STDIN"
                ) as copy,
            ):
                for i in range(rows_per_doc):
                    vec = [rng.gauss(0, 1) for _ in range(EMBEDDING_DIM)]
                    copy.write_row(
                        (doc_id, i, "text", "s", "h", f"c{i}", 1, 1, '[{"page": 1}]', 1, "english", vector_literal(vec))
                    )
        conn.execute("ANALYZE chunks")
        target = _scalar(conn, "SELECT id FROM documents WHERE slug = 'd3'")
        query = vector_literal([rng.gauss(0, 1) for _ in range(EMBEDDING_DIM)])
        # `document_id + 0` hides the btree index: with it the planner (rightly) filters first and sorts 300 rows
        # exactly; here we want to observe the HNSW path that medium-selectivity filters take
        sql = """SELECT count(*) FROM (SELECT id FROM chunks WHERE document_id + 0 = %s
                  ORDER BY embedding <=> %s::vector LIMIT 20) t"""

        def run(iterative: str) -> int:
            with conn.transaction():
                conn.execute("SET LOCAL enable_seqscan = off")
                conn.execute("SET LOCAL hnsw.ef_search = 20")
                conn.execute(f"SET LOCAL hnsw.iterative_scan = {iterative}")
                plan = "\n".join(r[0] for r in conn.execute("EXPLAIN " + sql, (target, query)).fetchall())
                assert "chunks_embedding_hnsw_idx" in plan
                return int(_scalar(conn, sql, (target, query)))

        assert run("off") < 20  # ~20 nearest of 3,000 rows, ~10% from the wanted document
        assert run("relaxed_order") == 20


# ---------------------------------------------------------------- concurrency


def test_concurrent_uploads_of_the_same_bytes_create_one_document(
    container: Container, cleanup_documents: list[int]
) -> None:
    data = (CORPUS / "corvane-logistics-2025-annual-report.pdf").read_bytes() + b"\n%concurrency-test\n"
    meta = FilingMeta("Corvane Logistics plc", "Annual Report 2025 (copy)", 2025, "annual_report", "english")
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: container.ingest.execute(data, meta, "corvane-copy"), range(8)))
    cleanup_documents.append(results[0].document_id)
    assert sum(r.created for r in results) == 1
    assert len({r.document_id for r in results}) == 1


def test_a_slug_taken_by_different_bytes_is_a_conflict(container: Container) -> None:
    data = (CORPUS / "corvane-logistics-2025-annual-report.pdf").read_bytes() + b"\n%other-bytes\n"
    meta = FilingMeta("Corvane Logistics plc", "Annual Report 2025", 2025, "annual_report", "english")
    with pytest.raises(Conflict):
        container.ingest.execute(data, meta, "corvane-logistics-2025-annual-report")


# ---------------------------------------------------------------- answers and evaluation


def test_turkish_question_gets_a_cited_answer_from_the_right_filing(container: Container) -> None:
    result = container.ask.ask("Ledgerline'ın 2025 yılı hasılatı ne kadar oldu?", persist=False)
    assert "4.820,5" in result.answer and result.grounded
    cited = [p.hit for p in result.passages if p.marker in result.cited_markers]
    assert cited and all(h.company == "Ledgerline Holding A.Ş." and h.fiscal_year == 2025 for h in cited)


def test_unanswerable_question_abstains(container: Container) -> None:
    result = container.ask.ask("What is the annual salary of Corvane's chief executive?", persist=False)
    assert result.abstained and result.grounded and result.cited_markers == []


def test_evaluation_end_to_end(container: Container) -> None:
    summary, items = container.evaluation.run(load_questions(EVAL_FILE))
    retrieval = summary["retrieval"]
    assert summary["questions"] == 44 and summary["answerable"] == 40 and len(items) == 44
    # the claims the README makes, so a regression fails CI instead of silently going stale
    assert retrieval["hybrid"]["mrr"] >= max(retrieval["lexical"]["mrr"], retrieval["vector"]["mrr"])
    assert retrieval["hybrid+rerank"]["mrr"] > retrieval["hybrid"]["mrr"]
    assert retrieval["hybrid+rerank"]["recall@5"] >= 0.95
    answers = summary["answers"]
    assert answers["grounded_rate"] == 1.0
    assert answers["abstention_on_unanswerable"] == 1.0
    assert answers["accuracy"] >= 0.75
    run_id = container.repo.save_eval_run({"test": True}, summary, items)
    latest = container.repo.latest_eval_run()
    assert latest is not None and latest["id"] == run_id


def test_planner_cost_migration_applies_to_new_sessions(conn: Conn) -> None:
    assert _scalar(conn, "SHOW random_page_cost") == "1.1"
