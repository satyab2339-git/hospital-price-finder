import pytest
from fastapi.testclient import TestClient

from conftest import needs_data


@pytest.fixture(scope="module")
def client(index_built):
    from hpf.api.app import app
    with TestClient(app) as c:
        yield c


@needs_data
def test_health_and_lists(client):
    h = client.get("/health").json()
    assert h["ok"] and h["db"]["hospitals"] == 6 and h["llm"] is None
    assert len(client.get("/api/hospitals").json()["hospitals"]) == 6
    assert {p["id"] for p in client.get("/api/plans").json()["plans"]} >= {"trs_ac_hd", "healthselect_inarea"}


@needs_data
def test_code_search_and_prices(client):
    m = client.get("/api/codes/search", params={"q": "knee mri"}).json()["matches"]
    assert "73721" in [x["code"] for x in m[:3]]
    p = client.get("/api/prices", params={"code": "73721", "payer": "aetna"}).json()
    assert p["payer"] == "Aetna" and p["results"]
    assert all("data row" in r["citation"] for r in p["results"])


@needs_data
def test_chat_without_llm_uses_rule_based_lookup(client):
    r = client.post("/api/chat", json={"message": "What does a CT of the head cost at Methodist?"}).json()
    assert r["mode"] == "rules" and "70450" in r["answer"] and r["citations"]
    assert client.post("/api/chat", json={"message": "hi", "plan_id": "nope"}).status_code == 400
    r = client.post("/api/chat", json={"message": "Do I need surgery for my back pain?"}).json()
    assert "medical advice" in r["answer"]


@needs_data
def test_estimate(client):
    e = client.get("/api/estimate", params={"code": "73721", "hospital": "bumc", "plan_id": "trs_ac_hd"}).json()
    assert e["plan_terms"]["deductible"] == 3400
    assert 0 < e["estimate"]["patient_pays"] <= e["allowed_amount"]["amount"]
