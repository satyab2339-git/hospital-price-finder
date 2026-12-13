"""Vector stores: in-process NumPy (default, zero cost) and Postgres + pgvector.

Set DATABASE_URL (e.g. a free Supabase Postgres) to use pgvector; CI also runs the pgvector
backend against a real `pgvector/pgvector` service container.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .hybrid import topk


class NumpyStore:
    name = "numpy"

    def __init__(self, embeddings: np.ndarray, plan_ids: list[str]):
        self.emb = embeddings.astype(np.float32)
        self.plan_ids = np.asarray(plan_ids)

    def search(self, qvec: np.ndarray, k: int, plan_id: str | None = None) -> list[tuple[int, float]]:
        scores = self.emb @ qvec
        mask = (self.plan_ids == plan_id) if plan_id else None
        return [(i, float(scores[i])) for i in topk(scores, k, mask)]


class PgVectorStore:
    name = "pgvector"

    def __init__(self, dsn: str, dim: int, table: str = "plan_chunks"):
        import psycopg
        self.psycopg = psycopg
        self.dsn, self.dim, self.table = dsn, dim, table
        with psycopg.connect(dsn, autocommit=True) as c:
            c.execute("CREATE EXTENSION IF NOT EXISTS vector")
            c.execute(f"""CREATE TABLE IF NOT EXISTS {table} (
                idx INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE, plan_id TEXT, page INTEGER,
                section TEXT, text TEXT, fields JSONB, embedding vector({dim}))""")
            c.execute(f"CREATE INDEX IF NOT EXISTS {table}_hnsw ON {table} USING hnsw (embedding vector_cosine_ops)")
            c.execute(f"CREATE INDEX IF NOT EXISTS {table}_plan ON {table} (plan_id)")

    @staticmethod
    def _lit(v: np.ndarray) -> str:
        return "[" + ",".join(f"{x:.6f}" for x in v) + "]"

    def upsert(self, chunks: list[dict], embeddings: np.ndarray) -> None:
        with self.psycopg.connect(self.dsn, autocommit=True) as c, c.cursor() as cur:
            cur.execute(f"TRUNCATE {self.table}")
            cur.executemany(
                f"INSERT INTO {self.table} (idx, chunk_id, plan_id, page, section, text, fields, embedding) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s::vector)",
                [(i, ch["chunk_id"], ch["plan_id"], ch["page"], ch["section"], ch["text"],
                  json.dumps(ch.get("fields", {})), self._lit(e)) for i, (ch, e) in enumerate(zip(chunks, embeddings))])

    def search(self, qvec: np.ndarray, k: int, plan_id: str | None = None) -> list[tuple[int, float]]:
        with self.psycopg.connect(self.dsn) as c:
            c.execute("SET hnsw.ef_search = 200")  # plan filter is applied after the HNSW scan
            rows = c.execute(
                f"SELECT idx, 1 - (embedding <=> %s::vector) FROM {self.table} "
                "WHERE (%s::text IS NULL OR plan_id = %s) ORDER BY embedding <=> %s::vector LIMIT %s",
                [self._lit(qvec), plan_id, plan_id, self._lit(qvec), k]).fetchall()
        return [(int(i), float(s)) for i, s in rows]


def make_store(chunks: list[dict], embeddings: np.ndarray, sync: bool = False):
    dsn = os.environ.get("DATABASE_URL")
    if dsn:
        store = PgVectorStore(dsn, embeddings.shape[1])
        if sync:
            store.upsert(chunks, embeddings)
        return store
    return NumpyStore(embeddings, [c["plan_id"] for c in chunks])
