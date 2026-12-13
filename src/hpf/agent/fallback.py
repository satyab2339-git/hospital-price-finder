"""Rule-based answerer used when no LLM is available (no key, or daily quota reached).

It runs the same tools in a fixed order. It is also the baseline the LLM agent is compared
against in the evaluation.
"""
from __future__ import annotations

import re

from .. import config, tools
from ..ingest.normalize import PAYER_RULES
from . import guardrails

_PAYER_RX = [(re.compile(p, re.I), n) for p, n in PAYER_RULES]


def detect_payer(q: str) -> str | None:
    for rx, name in _PAYER_RX:
        if rx.search(q):
            return name
    return None


def detect_hospitals(q: str) -> list[str]:
    ql = q.lower()
    found = []
    keys = {"parkland": "parkland", "ut southwestern": "utsw", "utsw": "utsw", "clements": "utsw",
            "presbyterian": "thr_dallas", "texas health": "thr_dallas", "baylor": "bumc", "bumc": "bumc",
            "methodist": "methodist_dallas", "medical city": "medical_city_dallas"}
    for k, v in keys.items():
        if k in ql and v not in found:
            found.append(v)
    return found


def answer(question: str, plan_id: str | None = None) -> dict:
    chk = guardrails.check_input(question)
    if chk.medical_only:
        return {"answer": guardrails.MEDICAL_DISCLAIMER, "citations": [], "tool_results": [], "mode": "rules"}
    q = chk.text
    m = tools.search_procedure_codes(q, k=1)["matches"]
    if not m:
        return {"answer": "I couldn't match that to a procedure I have prices for.", "citations": [],
                "tool_results": [], "mode": "rules"}
    code = m[0]
    payer = detect_payer(q)
    plan = next((p for p in config.plans() if p["id"] == plan_id), None) if plan_id else None
    if plan and not payer:
        payer = plan["payer"]
    hosp = detect_hospitals(q)
    prices = tools.get_hospital_prices(code["code"], payer=payer, hospitals=hosp or None)
    results = [prices]
    lines = [f"{code['name']} (code {code['code']}):"]
    for r in prices["results"][:6]:
        bits = []
        if payer and r.get("payer_negotiated_median") is not None:
            bits.append(f"{payer} negotiated ${r['payer_negotiated_median']:,.2f}"
                        + (f" (range ${r['payer_negotiated_low']:,.2f}-${r['payer_negotiated_high']:,.2f})"
                           if r['payer_negotiated_low'] != r['payer_negotiated_high'] else ""))
        if r.get("cash_price") is not None:
            bits.append(f"cash ${r['cash_price']:,.2f}")
        if r.get("gross_charge") is not None:
            bits.append(f"list ${r['gross_charge']:,.2f}")
        cite = r.get("payer_citation") or r["citation"]
        lines.append(f"- {r['hospital']}: {', '.join(bits) or 'no dollar price listed'} (source: {cite})")
    if not prices["results"]:
        lines.append("No prices found in the hospital files for this code.")
    if plan and prices["results"]:
        target = hosp[0] if hosp else prices["results"][0]["hospital_id"]
        est = tools.estimate_out_of_pocket(code["code"], target, plan["id"])
        results.append(est)
        if est.get("estimate"):
            t = est["plan_terms"]
            lines.append(f"\nOn {plan['name']} at {est['allowed_amount']['hospital_name']}, you would pay about "
                         f"${est['estimate']['patient_pays']:,.2f} of the ${est['allowed_amount']['amount']:,.2f} "
                         f"{plan['payer']} negotiated rate, if none of your deductible is met yet. "
                         f"Plan terms: {t.get('cost_share_summary')}, deductible ${t['deductible'] or 0:,.0f} "
                         f"({t['service_cite']}; {t['deductible_cite']}).")
    lines.append("\nThese are facility prices; doctor fees may be billed separately.")
    if chk.medical_advice:
        lines.append(guardrails.MEDICAL_DISCLAIMER)
    return {"answer": "\n".join(lines), "citations": guardrails.citations_from(results), "tool_results": results,
            "mode": "rules"}
