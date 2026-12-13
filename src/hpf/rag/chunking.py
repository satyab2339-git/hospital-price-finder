"""Turn Summary of Benefits and Coverage PDFs into retrieval chunks.

SBCs follow a federal template: an "Important Questions" table (deductible, out-of-pocket
limit, ...), a "Common Medical Event" table (what you pay per service, in and out of
network), then prose sections (excluded services, rights, coverage examples).

Chunking is structure-aware:
  * every table row becomes one chunk, keeping its section header and the column names,
    so "Imaging (CT/PET scans, MRIs) | 20% coinsurance | 40% coinsurance" stays together;
    merged "Common Medical Event" cells are carried down to the rows below them;
  * prose is split into ~120-word windows with a 25-word overlap, never across sections.
Every chunk records plan id, page number and section for citations.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pdfplumber

WINDOW_WORDS = 120
OVERLAP_WORDS = 25


@dataclass
class Chunk:
    plan_id: str
    plan_name: str
    page: int
    section: str
    kind: str                     # "question" | "service" | "prose"
    text: str
    fields: dict = field(default_factory=dict)
    chunk_id: str = ""

    def __post_init__(self):
        if not self.chunk_id:
            h = hashlib.sha1(f"{self.plan_id}|{self.page}|{self.section}|{self.text}".encode()).hexdigest()[:10]
            self.chunk_id = f"{self.plan_id}:p{self.page}:{h}"

    def as_dict(self) -> dict:
        return asdict(self)


def _clean(s) -> str:
    if s is None:
        return ""
    s = str(s).replace("\u2019", "'").replace("\uf0b7", "-").replace("\u2022", "-").replace("-\n", "-")
    return re.sub(r"\s+", " ", s).strip()


def _drop_empty_columns(rows: list[list[str]]) -> list[list[str]]:
    if not rows:
        return rows
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    keep = [j for j in range(width) if any(r[j] for r in rows)]
    return [[r[j] for j in keep] for r in rows]


COST_CELL = re.compile(r"\$\s?\d|\d\s?%|no charge|not covered|copay|coinsurance|deductible does not apply|"
                       r"see limitations", re.I)


def _service_text(f: dict) -> str:
    t = f"{f['event']}: {f['service']}. In-network provider, you pay: {f['in_network']}."
    if f.get("out_of_network"):
        t += f" Out-of-network provider, you pay: {f['out_of_network']}."
    if f.get("limitations"):
        t += f" Limitations and exceptions: {f['limitations']}"
    return t


def _rows_from_table(table: list[list], page_no: int, plan_id: str, plan_name: str, state: dict) -> list[Chunk]:
    out: list[Chunk] = []
    rows = _drop_empty_columns([[_clean(c) for c in r] for r in table])
    pending: list[str] = []

    def flush_pending():
        if pending:
            txt = " ".join(pending)
            if len(txt.split()) >= 5:
                out.append(Chunk(plan_id, plan_name, page_no, state.get("section", "Important Questions"), "prose", txt))
            pending.clear()

    i = 0
    while i < len(rows):
        cells = rows[i]
        joined = " ".join(cells).lower()
        nonempty = [c for c in cells if c]
        if "services you may" in joined and ("what you will pay" in joined or "medical event" in joined or "common" in joined):
            flush_pending()
            nxt = " ".join(rows[i + 1]).lower() if i + 1 < len(rows) else ""
            both = joined + " " + nxt
            state["pay_cols"] = 2 if re.search(r"out-of-network|non-network|out of network", both) else 1
            state["mode"] = "services"
            state["section"] = "What You Will Pay"
            skip_sub = i + 1 < len(rows) and not COST_CELL.search(nxt) and re.search(r"network|provider|you will pay|medical event|information", nxt)
            i += 2 if skip_sub else 1
            continue
        if "important questions" in joined and "answers" in joined:
            flush_pending()
            state["mode"] = "questions"
            state["section"] = "Important Questions"
            i += 1
            continue
        if not nonempty:
            i += 1
            continue
        if state.get("mode") == "services" and not (nonempty[0].endswith("?") and len(nonempty) >= 2):
            flush_pending()
            cost_idx = [j for j, x in enumerate(nonempty) if COST_CELL.search(x)]
            if not cost_idx or cost_idx[0] == 0:
                # continuation line (wrapped service name or limitations text)
                if out and out[-1].kind == "service":
                    prev = out[-1]
                    extra = " ".join(nonempty)
                    if not cost_idx and len(nonempty) == 1 and len(extra.split()) <= 4 and not prev.fields["limitations"]:
                        prev.fields["service"] = (prev.fields["service"] + " " + extra).strip()
                    else:
                        prev.fields["limitations"] = (prev.fields.get("limitations", "") + " " + extra).strip()
                    prev.text = _service_text(prev.fields)
                elif re.match(r"^if you ", nonempty[0].lower()):
                    state["event"] = nonempty[0]
                i += 1
                continue
            k = cost_idx[0]
            service = nonempty[k - 1]
            if k >= 2:
                state["event"] = " ".join(nonempty[:k - 1])
            inn = nonempty[k]
            rest = nonempty[k + 1:]
            oon = ""
            if rest and re.match(r"^(\$|\d|no charge|not covered|facility charges|tier \d|deductible)", rest[0], re.I):
                oon, rest = rest[0], rest[1:]
            if re.search(r"total example cost|would pay is|cciio|www\.|^\d-\d{3}", service, re.I):
                out.append(Chunk(plan_id, plan_name, page_no, "Coverage Examples", "prose", " ".join(nonempty)))
                i += 1
                continue
            f = {"event": state.get("event", ""), "service": service, "in_network": inn, "out_of_network": oon,
                 "limitations": " ".join(rest)}
            out.append(Chunk(plan_id, plan_name, page_no, f"What You Will Pay: {f['event']}" if f["event"] else "What You Will Pay",
                             "service", _service_text(f), f))
            i += 1
            continue
        first = nonempty[0]
        if len(nonempty) >= 2 and first.endswith("?"):
            flush_pending()
            state["mode"] = "questions"
            q, a = first, nonempty[1]
            why = " ".join(nonempty[2:])
            text = f"Important question: {q} Answer: {a}" + (f" Why this matters: {why}" if why else "")
            out.append(Chunk(plan_id, plan_name, page_no, "Important Questions", "question", text,
                             {"question": q, "answer": a}))
        else:
            pending.append(" ".join(nonempty))
        i += 1
    flush_pending()
    return out


HEADING_RE = re.compile(
    r"^(Excluded Services & Other Covered Services|Your Rights to Continue Coverage|Your Grievance and Appeals Rights|"
    r"Does this plan provide Minimum Essential Coverage|Does this plan meet the Minimum Value Standards|"
    r"Language Access Services|About these Coverage Examples|Coverage Examples?|"
    r"Summary of Benefits and Coverage|The plan would be responsible for the other costs)", re.I)


def _prose_chunks(text: str, page_no: int, plan_id: str, plan_name: str, state: dict) -> list[Chunk]:
    out: list[Chunk] = []
    buf: list[str] = []

    def flush():
        words = " ".join(buf).split()
        step = WINDOW_WORDS - OVERLAP_WORDS
        for start in range(0, max(1, len(words)), step):
            piece = words[start:start + WINDOW_WORDS]
            if len(piece) >= 12:
                out.append(Chunk(plan_id, plan_name, page_no, state.get("section", "Overview"), "prose", " ".join(piece)))
            if start + WINDOW_WORDS >= len(words):
                break
        buf.clear()

    for line in text.splitlines():
        line = _clean(line)
        if not line:
            continue
        m = HEADING_RE.match(line)
        if m:
            flush()
            state["section"] = m.group(1)
        buf.append(line)
    flush()
    return out


def chunk_pdf(path: Path, plan_id: str, plan_name: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    state: dict = {}
    with pdfplumber.open(path) as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            tables = page.find_tables()
            tables = [t for t in tables if not any(
                o is not t and o.bbox[0] - 2 <= t.bbox[0] and o.bbox[1] - 2 <= t.bbox[1] and t.bbox[2] <= o.bbox[2] + 2
                and t.bbox[3] <= o.bbox[3] + 2 and (o.bbox != t.bbox or tables.index(o) < tables.index(t)) for o in tables)]
            for t in tables:
                chunks += _rows_from_table(t.extract(), page_no, plan_id, plan_name, state)
            bboxes = [t.bbox for t in tables]

            def outside(obj, bboxes=bboxes):
                x = (obj["x0"] + obj["x1"]) / 2
                y = (obj["top"] + obj["bottom"]) / 2
                return not any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in bboxes)

            rest = page.filter(outside).extract_text() or ""
            chunks += _prose_chunks(rest, page_no, plan_id, plan_name, state)
    # de-duplicate identical chunks (repeated page headers)
    seen, uniq = set(), []
    for c in chunks:
        key = (c.section, c.text)
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    return uniq
