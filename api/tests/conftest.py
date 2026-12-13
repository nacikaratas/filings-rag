from __future__ import annotations

import os
from collections.abc import Iterator

import psycopg
import pytest

from filings_rag.composition import Container, build, ingest_corpus
from filings_rag.config import Settings
from filings_rag.infrastructure.migrate import migrate
from tests.helpers import CORPUS

PG_IMAGE = "pgvector/pgvector:pg16"
# The Ryuk reaper container cannot publish its port on some Docker Desktop setups; containers are stopped by the
# context manager below anyway.
os.environ.setdefault("TESTCONTAINERS_RYUK_DISABLED", "true")


@pytest.fixture(scope="session")
def pg_url() -> Iterator[str]:
    from testcontainers.postgres import PostgresContainer

    with PostgresContainer(PG_IMAGE, driver=None) as pg:
        url = pg.get_connection_url()
        migrate(url)
        yield url


@pytest.fixture(scope="session")
def container(pg_url: str) -> Iterator[Container]:
    c = build(Settings(database_url=pg_url, seed_on_start=False, cors_origins="http://test"))
    ingest_corpus(c, CORPUS)
    yield c
    c.repo.close()


@pytest.fixture()
def conn(pg_url: str) -> Iterator[psycopg.Connection[tuple[object, ...]]]:
    with psycopg.connect(pg_url, autocommit=True) as connection:
        yield connection


@pytest.fixture()
def cleanup_documents(pg_url: str) -> Iterator[list[int]]:
    """Documents a test adds are deleted afterwards, so the shared corpus (and the evaluation) stay untouched."""
    ids: list[int] = []
    yield ids
    if ids:
        with psycopg.connect(pg_url, autocommit=True) as connection:
            connection.execute("DELETE FROM documents WHERE id = ANY(%s)", (ids,))
