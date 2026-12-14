"""Plain words -> billing code. Hybrid (BM25 + bge-small vectors, RRF) over the code catalog.

Each catalog code is described by our own plain-language name and synonyms plus the
descriptions hospitals themselves use for that code in their price files. (Official AMA
CPT descriptors are copyrighted, so they are not shipped.)
"""
from __future__ import annotations

import os
import re
from collections import Counter
from functools import lru_cache

import numpy as np

from .. import config
from ..rag.embed import get_embedder
from ..rag.hybrid import BM25Index, rrf, topk

CODE_RE = re.compile(r"\b(\d{4}[0-9A-Z]|[A-V]\d{4})\b")
DRG_RE = re.compile(r"\b(?:ms-?)?drg\s*#?\s*(\d{1,3})\b", re.I)


# Chosen on eval/gold/code_queries.csv (see eval/results/RESULTS.md); overridable for ablations.
CODE_SEARCH_MODE = os.environ.get("HPF_CODE_SEARCH_MODE", "hybrid")
CODE_BM25_WEIGHT = float(os.environ.get("HPF_CODE_BM25_WEIGHT", "1.0"))


class CodeSearch:
    def __init__(self, hospital_descriptions: dict[tuple[str, str], list[str]] | None = None, embedder=None):
        self.items = config.code_catalog()
        hd = hospital_descriptions or {}
        self.texts = []
        for it in self.items:
            descs = hd.get((it["code_type"], it["code"]), [])[:3]
            t = f"{it['plain_name']}. Also called: {it['synonyms'].replace(';', ',')}. Category: {it['category']}."
            if descs:
                t += " Hospital billing descriptions: " + " | ".join(descs)
            self.texts.append(t)
        self.embedder = embedder or get_embedder()
        self.emb = self.embedder.embed_documents(self.texts)
        self.bm25 = BM25Index(self.texts)
        self.by_code = {(i["code"].upper()): n for n, i in enumerate(self.items)}

    def _result(self, n: int, score: float, method: str) -> dict:
        it = self.items[n]
        return {"code": it["code"], "code_type": it["code_type"], "name": it["plain_name"],
                "category": it["category"], "score": round(float(score), 4), "method": method}

    def search(self, query: str, k: int = 5, mode: str | None = None, bm25_weight: float | None = None) -> list[dict]:
        mode = mode or CODE_SEARCH_MODE
        bm25_weight = CODE_BM25_WEIGHT if bm25_weight is None else bm25_weight
        # 1) explicit code in the question wins
        m = DRG_RE.search(query)
        if m and ("MS-DRG", m.group(1).lstrip("0")) in config.catalog_codes():
            return [self._result(self.by_code[m.group(1).lstrip("0")], 1.0, "exact")]
        for c in CODE_RE.findall(query.upper()):
            if c in self.by_code:
                return [self._result(self.by_code[c], 1.0, "exact")]
        vec = self.emb @ self.embedder.embed_query(query)
        if mode == "vector":
            return [self._result(i, vec[i], "vector") for i in topk(vec, k)]
        bm = self.bm25.scores(query)
        if mode == "bm25":
            return [self._result(i, bm[i], "bm25") for i in topk(bm, k)]
        fused = rrf([topk(vec, 30), topk(bm, 30)], weights=[1.0, bm25_weight])[:k]
        return [self._result(i, vec[i], "hybrid") for i in fused]


def hospital_descriptions() -> dict[tuple[str, str], list[str]]:
    try:
        from ..pricedb import get_db
        rows = get_db().q("SELECT code_type, code, description, count(*) n FROM prices "
                          "WHERE description IS NOT NULL GROUP BY ALL ORDER BY n DESC")
    except Exception:
        return {}
    out: dict[tuple[str, str], Counter] = {}
    for r in rows:
        out.setdefault((r["code_type"], r["code"]), Counter())[r["description"].upper()] += r["n"]
    return {k: [d for d, _ in c.most_common(3)] for k, c in out.items()}


@lru_cache
def get_code_search() -> CodeSearch:
    return CodeSearch(hospital_descriptions())


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
