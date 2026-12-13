"""Normalize payer names, code types and money values across hospitals."""
from __future__ import annotations

import re

PAYER_RULES: list[tuple[str, str]] = [
    (r"blue\s*cross|bcbs|\bblue\s*shield|anthem|highmark|\bbcbstx\b|\bhcsc\b", "Blue Cross Blue Shield of Texas"),
    (r"\baetna\b|\bcvs\b", "Aetna"),
    (r"cigna|evernorth", "Cigna"),
    (r"united\s*health|\buhc\b|\bunited\b|optum|\bumr\b", "UnitedHealthcare"),
    (r"humana", "Humana"),
    (r"scott\s*(&|and)?\s*white\s*health\s*plan|\bswhp\b|baylor\s*scott.*health\s*plan", "Baylor Scott & White Health Plan"),
    (r"oscar", "Oscar"),
    (r"ambetter|centene|superior\s*health", "Ambetter / Superior (Centene)"),
    (r"molina", "Molina"),
    (r"wellpoint|amerigroup", "Wellpoint (Amerigroup)"),
    (r"parkland\s*community|\bpchp\b", "Parkland Community Health Plan"),
    (r"wellcare", "WellCare"),
    (r"multiplan|\bphcs\b", "MultiPlan"),
    (r"tricare|humana\s*military", "TRICARE"),
    (r"medicaid|chip\b", "Medicaid"),
    (r"medicare", "Medicare"),
    (r"imagine\s*health", "Imagine Health"),
]
_COMPILED = [(re.compile(p, re.I), name) for p, name in PAYER_RULES]


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and v != v)


def canonical_payer(raw: str | None) -> str | None:
    if _missing(raw):
        return None
    s = str(raw).strip()
    if not s:
        return None
    for rx, name in _COMPILED:
        if rx.search(s):
            return name
    return re.sub(r"\s+", " ", s).title()


def canonical_code_type(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip().upper().replace("_", "-")
    if s in {"CPT", "CPT4", "CPT-4", "HCPCS-I"}:
        return "CPT"
    if s.startswith("HCPCS") or s == "HCPC":
        return "HCPCS"
    if s in {"MS-DRG", "MSDRG", "DRG", "MS DRG"}:
        return "MS-DRG"
    return s or None


def canonical_code(code: str | None, code_type: str | None) -> str | None:
    if code is None:
        return None
    c = str(code).strip().upper()
    if not c:
        return None
    if code_type == "MS-DRG":
        c = re.sub(r"[^0-9]", "", c).lstrip("0") or "0"
    return c


_MONEY = re.compile(r"[^0-9.\-]")


def to_float(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = _MONEY.sub("", str(v))
    if s in {"", ".", "-"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def code_variants(code: str, code_type: str) -> set[str]:
    """Strings a hospital might use for this code (DRGs are often zero-padded)."""
    v = {code.upper()}
    if code_type == "MS-DRG":
        v |= {code.zfill(3), code.zfill(4), f"MS-DRG {code}", f"DRG {code}"}
    return v
