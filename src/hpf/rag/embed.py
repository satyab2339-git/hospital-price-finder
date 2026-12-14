"""Embedding and reranking models.

Production: BAAI/bge-small-en-v1.5 (384-d) for embeddings and cross-encoder/ms-marco-MiniLM-L-6-v2
as the reranker. BAAI/bge-reranker-base was evaluated too: it scored no better on this corpus and took
about 7 s per query on a 2-core CPU, against about 1 s for MiniLM (eval/results/RESULTS.md). Tests and offline runs set
HPF_EMBEDDER=hash to use a deterministic hashing embedder with no downloads.
"""
from __future__ import annotations

import hashlib
import os
import re
from functools import lru_cache

import numpy as np

EMBED_MODEL = os.environ.get("HPF_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.environ.get("HPF_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class HashEmbedder:
    """Deterministic bag-of-hashed-words + char-trigram embedder (offline/testing only)."""
    name = "hash-384"
    dim = 384

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = tokenize(text)
        feats = toks + [t[i:i + 3] for t in toks for i in range(max(1, len(t) - 2))]
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class BgeEmbedder:
    def __init__(self, model_name: str = EMBED_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device="cpu")
        self.name = model_name
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                            show_progress_bar=False), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        prefix = BGE_QUERY_PREFIX if "bge" in self.name.lower() else ""
        return np.asarray(self.model.encode([prefix + text], normalize_embeddings=True)[0], dtype=np.float32)


RERANK_MAX_TOKENS = int(os.environ.get("HPF_RERANK_MAX_TOKENS", "320"))


class CrossEncoderReranker:
    """Cross-encoder reranker. Pairs are scored in length-sorted batches so short chunks are not
    padded to the longest one in the batch, which matters on a 2-core CPU."""

    def __init__(self, model_name: str = RERANK_MODEL, max_tokens: int = RERANK_MAX_TOKENS):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, device="cpu", max_length=max_tokens)
        self.name = model_name

    def score(self, query: str, docs: list[str]) -> list[float]:
        if not docs:
            return []
        order = sorted(range(len(docs)), key=lambda i: len(docs[i]))
        scores = self.model.predict([(query, docs[i]) for i in order], batch_size=8, show_progress_bar=False)
        out = [0.0] * len(docs)
        for i, s in zip(order, scores):
            out[i] = float(s)
        return out


class OverlapReranker:
    """Cheap lexical reranker used when the cross-encoder is unavailable (offline tests)."""
    name = "token-overlap"

    def score(self, query: str, docs: list[str]) -> list[float]:
        q = set(tokenize(query))
        return [len(q & set(tokenize(d))) / (len(q) or 1) for d in docs]


@lru_cache
def get_embedder():
    if os.environ.get("HPF_EMBEDDER", "bge") == "hash":
        return HashEmbedder()
    return BgeEmbedder()


@lru_cache
def get_reranker(model_name: str | None = None):
    if os.environ.get("HPF_EMBEDDER", "bge") == "hash" or os.environ.get("HPF_RERANKER") == "overlap":
        return OverlapReranker()
    return CrossEncoderReranker(model_name or RERANK_MODEL)
