import json

from hpf.rag.hybrid import rrf


def test_rrf_prefers_documents_ranked_well_by_both():
    assert rrf([[1, 2, 3], [3, 1, 4]])[:2] == [1, 3]


def test_index_and_retrieval(index_built):
    meta = json.loads((index_built / "meta.json").read_text())
    assert meta["chunks"] > 200 and meta["kinds"]["service"] > 100
    from hpf.rag.retriever import get_retriever
    r = get_retriever()
    hits = r.retrieve("What is the overall deductible?", plan_id="trs_ac_hd", k=3)
    assert any(h.chunk["kind"] == "question" and "deductible" in h.chunk["text"].lower() for h in hits)
    hits = r.retrieve("emergency room care", plan_id="trs_ac_hd", k=3, mode="bm25", rerank=False)
    assert all(h.chunk["plan_id"] == "trs_ac_hd" for h in hits)
    assert "emergency room" in hits[0].chunk["text"].lower()
    assert hits[0].citation().startswith("TRS-ActiveCare HD")
