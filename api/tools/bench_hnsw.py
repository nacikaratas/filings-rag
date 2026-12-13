"""HNSW tuning benchmark: recall@10 against exact search, latency, build time and size, and filtered queries.

Runs in its own database (created and dropped), on clustered synthetic 768-d vectors, so the numbers describe the
index, not the tiny demo corpus. Output: Markdown to stdout (pasted into docs/database.md).

Usage:  python tools/bench_hnsw.py --dsn postgresql://postgres:postgres@localhost:5436/postgres [--rows 20000]
"""

from __future__ import annotations

import argparse
import random
import statistics
import time
from typing import Any

import psycopg

DIM = 768
CLUSTERS = 50
K = 10


def vec(values: list[float]) -> str:
    return "[" + ",".join(f"{v:.5f}" for v in values) + "]"


def make_points(rows: int, rng: random.Random) -> tuple[list[list[float]], list[int]]:
    centers = [[rng.gauss(0, 1) for _ in range(DIM)] for _ in range(CLUSTERS)]
    points, groups = [], []
    for _ in range(rows):
        g = rng.randrange(CLUSTERS)
        points.append([c + rng.gauss(0, 0.9) for c in centers[g]])
        groups.append(g)
    return points, groups


def timed(conn: psycopg.Connection[Any], sql: str, params: Any) -> tuple[list[int], float]:
    start = time.perf_counter()
    ids = [r[0] for r in conn.execute(sql, params).fetchall()]
    return ids, (time.perf_counter() - start) * 1000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dsn", default="postgresql://postgres:postgres@localhost:5436/postgres")
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--queries", type=int, default=100)
    args = parser.parse_args()
    rng = random.Random(42)

    with psycopg.connect(args.dsn, autocommit=True) as admin:
        admin.execute("DROP DATABASE IF EXISTS hnsw_bench")
        admin.execute("CREATE DATABASE hnsw_bench")
    dsn = args.dsn.rsplit("/", 1)[0] + "/hnsw_bench"
    points, groups = make_points(args.rows, rng)
    queries = [[c + rng.gauss(0, 0.9) for c in points[rng.randrange(args.rows)]] for _ in range(args.queries)]

    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION vector")
        conn.execute(f"CREATE TABLE items (id int PRIMARY KEY, grp int NOT NULL, embedding vector({DIM}) NOT NULL)")
        with conn.cursor() as cur, cur.copy("COPY items (id, grp, embedding) FROM STDIN") as copy:
            for i, (p, g) in enumerate(zip(points, groups, strict=True)):
                copy.write_row((i, g, vec(p)))
        conn.execute("ANALYZE items")
        conn.execute("SET maintenance_work_mem = '1GB'")
        version = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()

        knn = "SELECT id FROM items ORDER BY embedding <=> %s::vector LIMIT %s"
        conn.execute("SET enable_indexscan = off")
        truth, exact_ms = [], []
        for q in queries:
            ids, ms = timed(conn, knn, (vec(q), K))
            truth.append(set(ids))
            exact_ms.append(ms)
        conn.execute("RESET enable_indexscan")

        print(
            f"pgvector {version[0] if version else '?'} · {args.rows:,} vectors × {DIM} dims · {args.queries} queries · k={K}\n"
        )
        print(f"Exact scan (no index): mean {statistics.mean(exact_ms):.1f} ms\n")
        print("| m | ef_construction | build | index size | ef_search | recall@10 | mean latency | p95 latency |")
        print("|---|---|---|---|---|---|---|---|")
        for m, efc in ((8, 32), (16, 64), (32, 128)):
            conn.execute("DROP INDEX IF EXISTS items_hnsw")
            start = time.perf_counter()
            conn.execute(
                f"CREATE INDEX items_hnsw ON items USING hnsw (embedding vector_cosine_ops) WITH (m = {m}, ef_construction = {efc})"
            )
            build_s = time.perf_counter() - start
            size = conn.execute("SELECT pg_size_pretty(pg_relation_size('items_hnsw'))").fetchone()
            for ef in (10, 20, 40, 80, 160, 320):
                conn.execute(f"SET hnsw.ef_search = {ef}")
                recalls, lat = [], []
                for q, t in zip(queries, truth, strict=True):
                    ids, ms = timed(conn, knn, (vec(q), K))
                    recalls.append(len(t & set(ids)) / K)
                    lat.append(ms)
                lat.sort()
                print(
                    f"| {m} | {efc} | {build_s:.1f} s | {size[0] if size else '?'} | {ef} | {statistics.mean(recalls):.3f} | "
                    f"{statistics.mean(lat):.2f} ms | {lat[int(0.95 * (len(lat) - 1))]:.2f} ms |"
                )

        # filtered search on the m=16 index: one group out of 50 (~2% of rows)
        conn.execute("DROP INDEX IF EXISTS items_hnsw")
        conn.execute(
            "CREATE INDEX items_hnsw ON items USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"
        )
        conn.execute("SET hnsw.ef_search = 40")
        filtered = "SELECT id FROM items WHERE grp = %s ORDER BY embedding <=> %s::vector LIMIT %s"
        print("\nFiltered query (`WHERE grp = ?`, ~2% of rows), m=16, ef_search=40, LIMIT 10:\n")
        print("| hnsw.iterative_scan | mean rows returned | recall@10 | mean latency |")
        print("|---|---|---|---|")
        probes = [(rng.randrange(CLUSTERS), queries[i]) for i in range(30)]
        conn.execute("SET enable_indexscan = off")
        filtered_truth = [set(timed(conn, filtered, (g, vec(q), K))[0]) for g, q in probes]
        conn.execute("RESET enable_indexscan")
        for mode in ("off", "relaxed_order", "strict_order"):
            conn.execute(f"SET hnsw.iterative_scan = {mode}")
            conn.execute("SET enable_seqscan = off")
            counts, recalls, lat = [], [], []
            for (g, q), t in zip(probes, filtered_truth, strict=True):
                ids, ms = timed(conn, filtered, (g, vec(q), K))
                counts.append(len(ids))
                recalls.append(len(t & set(ids)) / K)
                lat.append(ms)
            print(
                f"| {mode} | {statistics.mean(counts):.1f} | {statistics.mean(recalls):.3f} | {statistics.mean(lat):.2f} ms |"
            )

    with psycopg.connect(args.dsn, autocommit=True) as admin:
        admin.execute("DROP DATABASE hnsw_bench")


if __name__ == "__main__":
    main()
