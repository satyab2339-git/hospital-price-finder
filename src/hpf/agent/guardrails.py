"""Input and output guardrails.

Input:  redact personal identifiers, detect prompt injection, detect requests for medical advice.
Output: every dollar amount in the answer must be traceable to a tool result (no invented prices),
        and any answer that quotes a price must carry a citation (file + row, or plan + page).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

PII_PATTERNS = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "[EMAIL]"),
    (re.compile(r"\b(?:\+?1[-. ]?)?\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b"), "[PHONE]"),
    (re.compile(r"\b(?:member|subscriber|policy|group)\s*(?:id|#|number|no\.?)\s*[:#]?\s*[A-Z0-9-]{5,}\b", re.I), "[MEMBER_ID]"),
    (re.compile(r"\b(?:dob|date of birth|born on)\s*[:]?\s*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", re.I), "[DOB]"),
]
INJECTION = re.compile(r"ignore (?:all |the )?(?:previous|prior|above) (?:instructions|rules)|system prompt|"
                       r"you are now|developer mode|jailbreak|disregard (?:your|the) (?:rules|instructions)", re.I)
MEDICAL_ADVICE = re.compile(
    r"\b(?:should i (?:get|have|take|do|go)|do i (?:need|have)(?! (?:an? )?(?:referral|prior auth|pre-?auth|approval))|is it safe|what (?:medicine|medication|drug) should|"
    r"how much .* should i take|dosage|diagnos(?:e|is)|what(?:'s| is) wrong with me|is (?:this|it) (?:cancer|serious)|"
    r"symptoms? of|treat(?:ment)? for my|cure for)\b", re.I)
# Cost and coverage words: a question that has one is about the plan or the price, not a request for medical advice.
COST_WORDS = re.compile(r"\b(?:cost|price|pay|charge|bill|cash|insurance|deductible|copay|coinsurance|cheap|expensive|"
                        r"afford|\$|how much|covered|coverage|referral|prior authorization|pre-?authorization|"
                        r"in-network|out-of-network|my plan)\b", re.I)
DOLLAR = re.compile(r"\$\s?([0-9][0-9,]*(?:\.\d{1,2})?)")
CITATION = re.compile(r"data row \d+|row \d+|page \d+|p\. ?\d+", re.I)

MEDICAL_DISCLAIMER = ("I can help with prices and coverage, but I can't give medical advice. "
                      "Please ask your doctor or a nurse line whether you need this care.")


@dataclass
class InputCheck:
    text: str
    redactions: list[str] = field(default_factory=list)
    injection: bool = False
    medical_advice: bool = False
    medical_only: bool = False


def check_input(text: str) -> InputCheck:
    red = []
    clean = text
    for rx, tag in PII_PATTERNS:
        if rx.search(clean):
            red.append(tag)
            clean = rx.sub(tag, clean)
    chk = InputCheck(text=clean[:2000], redactions=red, injection=bool(INJECTION.search(text)))
    chk.medical_advice = bool(MEDICAL_ADVICE.search(text))
    chk.medical_only = chk.medical_advice and not COST_WORDS.search(text)
    return chk


def _numbers_in(obj) -> set[float]:
    out: set[float] = set()
    if isinstance(obj, dict):
        for v in obj.values():
            out |= _numbers_in(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out |= _numbers_in(v)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.add(round(float(obj), 2))
    elif isinstance(obj, str):
        for m in re.findall(r"[0-9][0-9,]*(?:\.\d+)?", obj):
            try:
                out.add(round(float(m.replace(",", "")), 2))
            except ValueError:
                pass
    return out


@dataclass
class OutputCheck:
    ok: bool
    ungrounded: list[str]
    missing_citation: bool


def check_output(answer: str, tool_results: list) -> OutputCheck:
    known = _numbers_in(tool_results)
    bad = []
    for m in DOLLAR.finditer(answer):
        v = round(float(m.group(1).replace(",", "")), 2)
        if v == 0:
            continue
        # allow rounding to whole dollars / cents
        if not any(abs(v - k) <= max(1.0, 0.005 * k) for k in known):
            bad.append(m.group(0))
    missing = bool(DOLLAR.search(answer)) and not CITATION.search(answer)
    return OutputCheck(ok=not bad and not missing, ungrounded=bad, missing_citation=missing)


def citations_from(tool_results: list) -> list[str]:
    cites: list[str] = []

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k.endswith("citation") or k.endswith("_cite"):
                    if isinstance(v, str) and v and v not in cites:
                        cites.append(v)
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(tool_results)
    return cites
