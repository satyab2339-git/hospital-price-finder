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
    s = str(s).replace("’", "'").replace("", "-").replace("•", "-")
    s = re.sub(r"(?<=\w)-\n(?=\w)", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _is_header_row(cells: list[str]) -> bool:
    j = " ".join(cells).lower()
    return ("important questions" in j and "answers" in j) or "common medical event" in j or (
        "network provider" in j and "you will pay" in j and not any(re.search(r"\$|%|no charge|not covered", c.lower()) for c in cells))


def _rows_from_table(table: list[list], page_no: int, plan_id: str, plan_name: str, state: dict) -> list[Chunk]:
    out: list[Chunk] = []
    for raw in table:
        cells = [_clean(c) for c in raw]
        if not any(cells) or _is_header_row(cells):
            j = " ".join(cells).lower()
            if "important questions" in j:
                state["mode"] = "questions"
            elif "common medical event" in j or "services you may need" in j:
                state["mode"] = "services"
            continue
        nonempty = [c for c in cells if c]
        first = cells[0]
        if first.endswith("?") or (state.get("mode") == "questions" and len(nonempty) >= 2 and "?" in first):
            state["mode"] = "questions"
            q, a = first, (cells[1] if len(cells) > 1 else "")
            why = " ".join(cells[2:]).strip()
            text = f"Important question: {q} Answer: {a}" + (f" Why this matters: {why}" if why else "")
            out.append(Chunk(plan_id, plan_name, page_no, "Important Questions", "question", text,
                             {"question": q, "answer": a}))
            continue
        if state.get("mode") == "services" or re.match(r"^if you ", first.lower()) or len(cells) >= 5:
            state["mode"] = "services"
            # template columns: event | service | in-network | out-of-network | limitations
            if len(cells) >= 5:
                event, service, inn, oon, lim = cells[0], cells[1], cells[2], cells[3], " ".join(cells[4:])
            elif len(cells) == 4:
                event, service, inn, oon, lim = "", cells[0], cells[1], cells[2], cells[3]
            else:
                event, service, inn, oon, lim = "", cells[0], cells[1] if len(cells) > 1 else "", "", cells[2] if len(cells) > 2 else ""
            if event:
                state["event"] = event
            event = state.get("event", "")
            if not service and not inn:
                continue
            if not service and out and out[-1].kind == "service":  # continuation of the previous row
                prev = out[-1]
                prev.fields["limitations"] = (prev.fields.get("limitations", "") + " " + lim).strip()
                prev.text += " " + lim
                continue
            text = (f"Common medical event: {event}. Service: {service}. In-network provider (you pay): {inn}. "
                    f"Out-of-network provider (you pay): {oon}." + (f" Limitations and exceptions: {lim}" if lim else ""))
            out.append(Chunk(plan_id, plan_name, page_no, f"Common Medical Event: {event}" if event else "Services",
                             "service", text, {"event": event, "service": service, "in_network": inn,
                                               "out_of_network": oon, "limitations": lim}))
            continue
        text = " ".join(nonempty)
        if len(text.split()) >= 6:
            out.append(Chunk(plan_id, plan_name, page_no, state.get("section", "Table"), "prose", text))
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
            tables = page.find_tables(table_settings={"vertical_strategy": "lines", "horizontal_strategy": "lines"})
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
