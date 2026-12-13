"""pgvector backend against a real Postgres (CI starts a pgvector/pgvector service container)."""
import os

import numpy as np
import pytest

from hpf.rag.store import NumpyStore, PgVectorStore

pytestmark = [pytest.mark.pgvector,
              pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="DATABASE_URL not set")]


def test_pgvector_matches_numpy():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(300, 384)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    chunks = [{"chunk_id": f"c{i}", "plan_id": "a" if i % 2 else "b", "page": 1, "section": "s", "text": f"t{i}"}
              for i in range(300)]
    pg = PgVectorStore(os.environ["DATABASE_URL"], 384, table="test_chunks")
    pg.upsert(chunks, emb)
    npy = NumpyStore(emb, [c["plan_id"] for c in chunks])
    for q in emb[:10]:
        for plan in (None, "a"):
            a = [i for i, _ in npy.search(q, 5, plan)]
            b = [i for i, _ in pg.search(q, 5, plan)]
            assert len(set(a) & set(b)) >= 4
            assert a[0] == b[0]
