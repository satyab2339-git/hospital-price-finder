"""The agent's tools as plain functions. `hpf.mcp_server` exposes the same functions over MCP,
and `hpf.agent` calls them through MCP (or directly when HPF_TOOLS_VIA_MCP=0).

Every tool result carries the citations (file + row, or plan + page) the answer must repeat.
"""
from __future__ import annotations

from . import config
from .codes.search import get_code_search
from .pricedb import get_db
from .rag import benefits
from .rag.retriever import get_retriever


def _catalog_entry(code: str) -> dict | None:
    return next((c for c in config.code_catalog() if c["code"].upper() == str(code).upper().lstrip("0") or
                 c["code"].upper() == str(code).upper()), None)


def search_procedure_codes(query: str, k: int = 5) -> dict:
    """Find billing codes (CPT, HCPCS, MS-DRG) for a procedure described in plain words."""
    return {"query": query, "matches": get_code_search().search(query, k=k)}


def list_hospitals() -> dict:
    """List the Dallas-area hospitals in the database with their ids."""
    db = get_db()
    rows = {r["hospital_id"]: r for r in db.hospitals()}
    return {"hospitals": [{"id": h["id"], "name": h["name"], "system": h["system"], "zip": h["zip"],
                           "price_rows": rows.get(h["id"], {}).get("rows", 0)} for h in config.hospitals()]}


def list_plans() -> dict:
    """List the insurance plans whose Summary of Benefits documents are indexed."""
    return {"plans": [{"id": p["id"], "name": p["name"], "payer": p["payer"]} for p in config.plans()]}


def get_hospital_prices(code: str, payer: str | None = None, hospitals: list[str] | None = None,
                        setting: str | None = None) -> dict:
    """Prices for one billing code at each hospital: list price (gross charge), cash price, and the
    negotiated rate range for an insurer if `payer` is given. Sorted cheapest first."""
    db = get_db()
    entry = _catalog_entry(code)
    code_norm = entry["code"] if entry else str(code).upper()
    hids = db.resolve_hospitals(hospitals) if hospitals else None
    rows = db.price_summary(code_norm, payer=payer, hospital_ids=hids, setting=setting)
    out = []
    for r in rows:
        item = {"hospital_id": r["hospital_id"], "hospital": r["hospital_name"],
                "hospital_description": r["description"], "gross_charge": r["gross_charge"],
                "cash_price": r["cash_price"], "citation": r["citation"]}
        if payer:
            item.update(payer_negotiated_median=r["payer_median"], payer_negotiated_low=r["payer_low"],
                        payer_negotiated_high=r["payer_high"], payer_rate_rows=r["payer_rows"])
            if r.get("payer_citation"):
                item["payer_citation"] = r["payer_citation"]
            if r.get("any_derived"):
                item["note"] = "some negotiated rates are a percent of charges; dollar value derived from the gross charge"
        out.append(item)
    return {"code": code_norm, "code_type": entry["code_type"] if entry else None,
            "procedure": entry["plain_name"] if entry else None,
            "payer": db.resolve_payer(payer) if payer else None, "results": out,
            "note": None if out else "No prices found for this code at the selected hospitals."}


def search_plan_documents(plan_id: str, question: str, k: int = 4) -> dict:
    """Search a plan's Summary of Benefits and Coverage (hybrid search + rerank). Returns passages with page numbers."""
    hits = get_retriever().retrieve(question, plan_id=plan_id, k=k)
    return {"plan_id": plan_id, "question": question,
            "passages": [{"text": h.chunk["text"], "page": h.chunk["page"], "section": h.chunk["section"],
                          "citation": h.citation(), "score": round(h.score, 3)} for h in hits]}


def estimate_out_of_pocket(code: str, hospital: str, plan_id: str, deductible_already_paid: float = 0.0,
                           out_of_pocket_already_paid: float = 0.0) -> dict:
    """Estimate what a patient on `plan_id` pays for `code` at `hospital` (in-network): finds the
    insurer's negotiated rate in the hospital file, reads deductible / copay / coinsurance from the
    plan document, and does the math. Assumes nothing else was paid this year unless told."""
    db = get_db()
    entry = _catalog_entry(code)
    if not entry:
        return {"error": f"Code {code} is not in the supported catalog. Use search_procedure_codes first."}
    hids = db.resolve_hospitals([hospital]) or []
    if not hids:
        return {"error": f"Unknown hospital '{hospital}'. Use list_hospitals."}
    plan = next((p for p in config.plans() if p["id"] == plan_id), None)
    if not plan:
        return {"error": f"Unknown plan '{plan_id}'. Use list_plans."}
    hid = hids[0]
    allowed = db.allowed_amount(entry["code"], hid, plan["payer"], plan_contains=plan.get("rate_plan_hint"))
    terms = benefits.plan_terms(get_retriever(), plan_id,
                                benefits.sbc_service_query(entry["code"], entry["code_type"], entry["category"],
                                                           entry["plain_name"]))
    result = {"procedure": entry["plain_name"], "code": entry["code"], "hospital_id": hid,
              "plan": plan["name"], "payer": plan["payer"], "plan_terms": benefits.as_dict(terms)}
    if not allowed:
        cash = db.price_summary(entry["code"], hospital_ids=[hid])
        result["error"] = (f"No {plan['payer']} negotiated rate for this code at this hospital.")
        if cash:
            result["cash_price"] = cash[0]["cash_price"]
            result["cash_citation"] = cash[0]["citation"]
        return result
    result["allowed_amount"] = allowed
    if terms.cost_share is None:
        result["error"] = "Could not find the cost-sharing row for this service in the plan document."
        return result
    ded_left = max((terms.deductible or 0.0) - deductible_already_paid, 0.0)
    oop_left = None if terms.oop_max is None else max(terms.oop_max - out_of_pocket_already_paid, 0.0)
    est = benefits.estimate_oop(allowed["amount"], terms.cost_share, ded_left, oop_left)
    result["estimate"] = est
    result["assumptions"] = [
        "In-network care; uses the median negotiated rate across this insurer's plans in the hospital file.",
        f"Deductible already paid this year: ${deductible_already_paid:,.2f}.",
        "Facility charge only; doctor (professional) fees, anesthesia and extra services may be billed separately.",
    ]
    return result


TOOLS = [search_procedure_codes, list_hospitals, list_plans, get_hospital_prices, search_plan_documents,
         estimate_out_of_pocket]
