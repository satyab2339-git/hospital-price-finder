"""Shared retrieval utilities: BM25, cosine top-k and reciprocal rank fusion."""
from __future__ import annotations

import numpy as np
from rank_bm25 import BM25Okapi

from .embed import tokenize


class BM25Index:
    def __init__(self, texts: list[str]):
        self.bm25 = BM25Okapi([tokenize(t) or ["_"] for t in texts])

    def scores(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)


def topk(scores: np.ndarray, k: int, mask: np.ndarray | None = None) -> list[int]:
    s = scores.copy()
    if mask is not None:
        s[~mask] = -np.inf
    k = min(k, int(np.isfinite(s).sum()))
    if k <= 0:
        return []
    idx = np.argpartition(-s, k - 1)[:k]
    return [int(i) for i in idx[np.argsort(-s[idx])]]


def rrf(rankings: list[list[int]], k: int = 60, weights: list[float] | None = None) -> list[int]:
    """Reciprocal rank fusion (Cormack et al. 2009)."""
    weights = weights or [1.0] * len(rankings)
    score: dict[int, float] = {}
    for w, ranking in zip(weights, rankings):
        for rank, doc in enumerate(ranking):
            score[doc] = score.get(doc, 0.0) + w / (k + rank + 1)
    return sorted(score, key=lambda d: -score[d])
