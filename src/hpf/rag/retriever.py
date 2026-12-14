"""Retrieval over plan documents: BM25 and vector top-k, fused with weighted RRF, then optionally
reranked with a cross-encoder. Every stage can be switched on or off, and the app's defaults are the
ones the evaluation supports (eval/results/RESULTS.md): vector search with k=5 for open questions,
and vector search plus reranking for the benefit-table lookup behind cost estimates."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import config
from .embed import get_embedder, get_reranker
from .hybrid import BM25Index, rrf, topk
from .store import make_store

# App defaults, chosen on the RAG eval set (see eval/results/RESULTS.md). Overridable per call
# and by environment variable, so each stage can be switched on or off for ablations.
DEFAULT_K = 5
DEFAULT_CANDIDATES = 20
DEFAULT_MODE = os.environ.get("HPF_RETRIEVAL_MODE", "vector")
DEFAULT_RERANK = os.environ.get("HPF_RERANK", "0") == "1"
BM25_WEIGHT = float(os.environ.get("HPF_BM25_WEIGHT", "1.0"))


@dataclass
class Hit:
    chunk: dict
    score: float

    def citation(self) -> str:
        c = self.chunk
        return f"{c['plan_name']} SBC, page {c['page']}"


class PlanRetriever:
    def __init__(self, chunks: list[dict], embeddings: np.ndarray | None = None, embedder=None, reranker=None,
                 sync_store: bool = False):
        self.chunks = chunks
        self.embedder = embedder or get_embedder()
        self._reranker = reranker
        if embeddings is None or embeddings.shape[0] != len(chunks):
            embeddings = self.embedder.embed_documents([c["text"] for c in chunks])
        self.emb = embeddings
        self.store = make_store(chunks, embeddings, sync=sync_store)
        self.bm25 = BM25Index([c["text"] for c in chunks])
        self.plan_ids = np.asarray([c["plan_id"] for c in chunks])

    @property
    def reranker(self):
        if self._reranker is None:
            self._reranker = get_reranker()
        return self._reranker

    def retrieve(self, query: str, plan_id: str | None = None, k: int = DEFAULT_K, mode: str | None = None,
                 rerank: bool | None = None, candidates: int = DEFAULT_CANDIDATES, timings: dict | None = None,
                 bm25_weight: float | None = None) -> list[Hit]:
        mode = mode or DEFAULT_MODE
        rerank = DEFAULT_RERANK if rerank is None else rerank
        bm25_weight = BM25_WEIGHT if bm25_weight is None else bm25_weight
        t0 = time.perf_counter()
        n = max(k, candidates)
        ranks = []
        if mode in ("hybrid", "vector"):
            ranks.append([i for i, _ in self.store.search(self.embedder.embed_query(query), n, plan_id)])
        if mode in ("hybrid", "bm25"):
            mask = (self.plan_ids == plan_id) if plan_id else None
            ranks.append(topk(self.bm25.scores(query), n, mask))
        weights = [1.0, bm25_weight] if mode == "hybrid" else None
        cand = rrf(ranks, weights=weights)[:n] if len(ranks) > 1 else ranks[0][:n]
        t1 = time.perf_counter()
        if rerank and cand:
            scores = self.reranker.score(query, [self.chunks[i]["text"] for i in cand])
            order = sorted(zip(cand, scores), key=lambda x: -x[1])
        else:
            order = [(i, 1.0 / (r + 1)) for r, i in enumerate(cand)]
        if timings is not None:
            timings["retrieve_ms"] = round((t1 - t0) * 1000, 1)
            timings["rerank_ms"] = round((time.perf_counter() - t1) * 1000, 1)
        return [Hit(self.chunks[i], float(s)) for i, s in order[:k]]


def load_index(index_dir: Path | None = None) -> tuple[list[dict], np.ndarray | None, dict]:
    d = Path(index_dir or config.INDEX_DIR)
    chunks = [json.loads(line) for line in (d / "plan_chunks.jsonl").read_text().splitlines() if line.strip()]
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    emb = None
    if (d / "plan_embeddings.npy").exists() and meta.get("embedder") == get_embedder().name:
        emb = np.load(d / "plan_embeddings.npy")
    return chunks, emb, meta


@lru_cache
def get_retriever() -> PlanRetriever:
    chunks, emb, _ = load_index()
    return PlanRetriever(chunks, emb)
