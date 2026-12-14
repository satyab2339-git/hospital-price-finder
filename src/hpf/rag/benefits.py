"""Read cost-sharing terms out of retrieved SBC chunks and estimate out-of-pocket cost.

The math is deterministic on purpose: the LLM never does arithmetic on money. Retrieval
(hybrid + rerank) finds the right SBC row; small parsers read the dollar and percent terms;
`estimate_oop` applies deductible -> copay/coinsurance -> out-of-pocket maximum.
"""
from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass

from .retriever import PlanRetriever

MONEY = re.compile(r"\$\s?([0-9][0-9,]*(?:\.\d{2})?)")
PCT = re.compile(r"(\d{1,3})\s?%")


def _money(s: str) -> float:
    return float(s.replace(",", ""))


@dataclass
class CostShare:
    raw: str
    copay: float | None = None
    coinsurance: float | None = None      # fraction, e.g. 0.2
    deductible_applies: bool = True
    not_covered: bool = False
    no_charge: bool = False

    def describe(self) -> str:
        if self.not_covered:
            return "not covered"
        if self.no_charge and self.copay is None and not self.coinsurance:
            return "no charge" + (" after deductible" if self.deductible_applies else "")
        parts = []
        if self.copay is not None:
            parts.append(f"${self.copay:,.0f} copay")
        if self.coinsurance:
            parts.append(f"{self.coinsurance:.0%} coinsurance")
        s = " then ".join(parts) or self.raw
        return s + ("" if self.deductible_applies else " (deductible does not apply)")


def parse_cost_share(text: str) -> CostShare:
    t = " ".join((text or "").split())
    tl = t.lower()
    cs = CostShare(raw=t)
    if not t:
        return cs
    if re.search(r"not covered|no coverage|not a covered", tl) and not MONEY.search(t) and not PCT.search(t):
        cs.not_covered = True
        return cs
    # Only read the first clause (before ';' or 'for out-of-network'), which is the in-network term.
    head = re.split(r";|\bfor (?:non-?|out[- ]of[- ])network\b", t, maxsplit=1, flags=re.I)[0]
    hl = head.lower()
    if re.search(r"copay|co-pay|per visit|/visit|per admission|/day", hl):
        m = MONEY.search(head)
        if m:
            cs.copay = _money(m.group(1))
    p = re.search(r"(\d{1,3})\s?%\s*(?:coinsurance|co-insurance)?", hl)
    if p:
        cs.coinsurance = int(p.group(1)) / 100
    if "no charge" in hl or "$0" in hl.replace(" ", "") and cs.coinsurance is None:
        cs.no_charge = cs.copay in (None, 0) and not cs.coinsurance
        if cs.copay == 0:
            cs.copay = None
    if re.search(r"deductible (?:does not|doesn't) apply|not subject to (?:the )?deductible|before deductible|"
                 r"deductible waived", tl):
        cs.deductible_applies = False
    elif cs.copay is not None and not cs.coinsurance and "after deductible" not in tl and "deductible applies" not in tl:
        # SBC convention: a flat copay usually is not subject to the deductible unless it says so
        cs.deductible_applies = False
    elif cs.no_charge and "deductible" not in tl:
        cs.deductible_applies = False
    return cs


def parse_amount_for_individual(answer: str) -> float | None:
    """'$3,200 individual / $6,400 family' -> 3200. Prefers the in-network individual figure."""
    a = " ".join((answer or "").split())
    if re.match(r"^\s*\$?0\b|^no\b|^none\b", a.lower()):
        return 0.0
    m = re.search(r"\$\s?([0-9][0-9,]*)\s*(?:/|per\s+|for\s+(?:an?\s+)?)?(?:individual|person|participant|member|employee|single|self)", a, re.I)
    if m:
        return _money(m.group(1))
    m = MONEY.search(a)
    return _money(m.group(1)) if m else None


# --------------------------------------------------------------------------- service mapping

def sbc_service_query(code: str, code_type: str, category: str, name: str) -> str:
    n = name.lower()
    if code_type == "MS-DRG":
        if category == "Inpatient" and any(w in n for w in ("delivery", "cesarean", "newborn")):
            return "If you are pregnant: childbirth/delivery facility services"
        if "psychos" in n:
            return "If you need mental health services: inpatient services"
        return "If you have a hospital stay: facility fee (e.g., hospital room)"
    if category == "Imaging":
        if code in {"77067", "G0202"}:
            return "Preventive care/screening/immunization (screening mammogram)"
        if any(w in n for w in ("ct ", "ct scan", "mri", "nuclear", "angiography")) or n.startswith("ct"):
            return "If you have a test: imaging (CT/PET scans, MRIs)"
        return "If you have a test: diagnostic test (x-ray, blood work)"
    if category in {"Lab", "Sleep"} or (category == "Heart" and code != "93452"):
        return "If you have a test: diagnostic test (x-ray, blood work)"
    if category == "Office visit":
        return "If you visit a health care provider's office or clinic: primary care visit to treat an injury or illness"
    if category == "Preventive":
        return "Preventive care/screening/immunization"
    if category == "Emergency":
        return "If you need immediate medical attention: emergency room care"
    if category == "Mental health":
        return "If you need mental health, behavioral health, or substance abuse services: outpatient services"
    if category == "Physical therapy":
        return "If you need help recovering or have other special health needs: rehabilitation services"
    if category == "Maternity":
        return "If you are pregnant: childbirth/delivery facility services"
    return "If you have outpatient surgery: facility fee (e.g., ambulatory surgery center)"


@dataclass
class PlanTerms:
    plan_id: str
    plan_name: str
    deductible: float | None
    deductible_cite: str | None
    oop_max: float | None
    oop_cite: str | None
    service: str | None
    cost_share: CostShare | None
    service_cite: str | None
    service_text: str | None


def _best(hits, kind: str):
    for h in hits:
        if h.chunk.get("kind") == kind:
            return h
    return hits[0] if hits else None


# The benefit table has look-alike rows (emergency room vs urgent care, specialist vs primary care).
# A cross-encoder over a short candidate list picks the right row: 100% of cost-share fields on the
# eval set, against 90.8% for vector search alone. Deductible and out-of-pocket questions are exact
# matches already, so they skip the reranker.
SERVICE_RERANK = os.environ.get("HPF_SERVICE_RERANK", "1") != "0"
SERVICE_CANDIDATES = int(os.environ.get("HPF_SERVICE_CANDIDATES", "10"))


def plan_terms(retriever: PlanRetriever, plan_id: str, service_query: str, **kw) -> PlanTerms:
    """Deductible, out-of-pocket limit and the service row's cost share. Keyword arguments override
    the retrieval settings for every lookup (used by the evaluation's ablations)."""
    svc_kw = kw or {"rerank": SERVICE_RERANK, "candidates": SERVICE_CANDIDATES}
    ded = _best(retriever.retrieve("What is the overall deductible?", plan_id=plan_id, **kw), "question")
    oop = _best(retriever.retrieve("What is the out-of-pocket limit for this plan?", plan_id=plan_id, **kw), "question")
    svc = _best(retriever.retrieve(service_query, plan_id=plan_id, **svc_kw), "service")
    plan_name = (ded or svc or oop).chunk["plan_name"] if (ded or svc or oop) else plan_id
    return PlanTerms(
        plan_id=plan_id, plan_name=plan_name,
        deductible=parse_amount_for_individual(ded.chunk["fields"].get("answer", ded.chunk["text"])) if ded else None,
        deductible_cite=ded.citation() if ded else None,
        oop_max=parse_amount_for_individual(oop.chunk["fields"].get("answer", oop.chunk["text"])) if oop else None,
        oop_cite=oop.citation() if oop else None,
        service=svc.chunk["fields"].get("service") if svc else None,
        cost_share=parse_cost_share(svc.chunk["fields"].get("in_network", "")) if svc else None,
        service_cite=svc.citation() if svc else None,
        service_text=svc.chunk["text"] if svc else None,
    )


def estimate_oop(allowed: float, cs: CostShare, deductible_remaining: float, oop_remaining: float | None) -> dict:
    """Patient share of one in-network claim. Returns amount and the steps used."""
    steps = []
    if cs.not_covered:
        return {"patient_pays": round(allowed, 2), "plan_pays": 0.0,
                "steps": ["The plan document lists this service as not covered, so the full price is yours."]}
    pay = 0.0
    remaining = allowed
    if cs.deductible_applies and deductible_remaining > 0:
        d = min(remaining, deductible_remaining)
        pay += d
        remaining -= d
        steps.append(f"Deductible: you pay the first ${d:,.2f} (${deductible_remaining:,.2f} of deductible left).")
    if remaining > 0 and cs.copay:
        c = min(cs.copay, remaining)
        pay += c
        remaining -= c
        steps.append(f"Copay: ${c:,.2f}.")
    if remaining > 0 and cs.coinsurance:
        ci = round(remaining * cs.coinsurance, 2)
        pay += ci
        steps.append(f"Coinsurance: {cs.coinsurance:.0%} of the remaining ${remaining:,.2f} = ${ci:,.2f}.")
    if remaining > 0 and cs.no_charge and not cs.copay and not cs.coinsurance:
        steps.append("After that the plan pays the rest (no charge).")
    if oop_remaining is not None and pay > oop_remaining:
        steps.append(f"Capped at your remaining out-of-pocket maximum of ${oop_remaining:,.2f}.")
        pay = oop_remaining
    pay = round(min(pay, allowed), 2)
    return {"patient_pays": pay, "plan_pays": round(allowed - pay, 2), "steps": steps}


def as_dict(obj) -> dict:
    d = asdict(obj)
    if isinstance(obj, PlanTerms) and obj.cost_share:
        d["cost_share_summary"] = obj.cost_share.describe()
    return d
