"""Streaming parsers for CMS hospital price transparency machine-readable files (MRFs).

Supports the CMS template layouts hospitals use in practice:
  * CSV "tall"  - one row per (item, payer, plan)            [v2.x / v3.x template]
  * CSV "wide"  - one row per item, a column per payer|plan  [v2.x / v3.x template]
  * CSV without the metadata header rows (older v1-style files)
  * JSON        - nested standard_charge_information array    [v2.x / v3.x template]

CSV files are scanned by DuckDB, which reads multi-GB files out of core and only
materialises rows whose billing code is in our catalog. JSON files are streamed item by
item with ijson, so memory stays flat no matter how large the file is.
Every output row keeps `source_file` and `source_row` so answers can cite exactly where a
number came from.
"""
from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pandas as pd

from .normalize import (canonical_code, canonical_code_type, canonical_payer, code_variants,
                        to_float)

log = logging.getLogger(__name__)

OUT_COLS = [
    "hospital_id", "source_file", "source_row", "description", "code", "code_type", "setting",
    "modifiers", "gross_charge", "discounted_cash", "min_charge", "max_charge", "payer_raw",
    "plan_raw", "payer", "negotiated_dollar", "negotiated_percentage", "negotiated_algorithm",
    "methodology", "estimated_amount",
]


@dataclass
class ParseStats:
    hospital_id: str
    source_file: str
    file_bytes: int
    layout: str = ""
    template_version: str | None = None
    last_updated_on: str | None = None
    hospital_name_in_file: str | None = None
    records_scanned: int = 0
    rows_kept: int = 0
    warnings: list[str] = field(default_factory=list)


def _infer_type(code: str) -> str | None:
    if re.fullmatch(r"\d{4}[0-9A-Z]", code):
        return "CPT"
    if re.fullmatch(r"[A-V]\d{4}", code):
        return "HCPCS"
    return None


class CodeMatcher:
    """Decides whether a (code, type) pair from a file is one of our catalog codes."""

    def __init__(self, catalog: set[tuple[str, str]]):
        self.catalog = catalog
        self.by_code: dict[str, list[str]] = {}
        for t, c in catalog:
            self.by_code.setdefault(c.upper(), []).append(t)
        self.raw_strings = sorted({v for t, c in catalog for v in code_variants(c, t)})

    def match(self, code, ctype) -> tuple[str, str] | None:
        if code is None or (isinstance(code, float) and pd.isna(code)):
            return None
        t = canonical_code_type(ctype) if ctype is not None and not (isinstance(ctype, float) and pd.isna(ctype)) else None
        c = canonical_code(code, t)
        if not c:
            return None
        if t is None:
            t = _infer_type(c)
        if t and (t, c) in self.catalog:
            return c, t
        # DRG files sometimes label the type loosely ("DRG", "APR"?): only accept MS-DRG.
        if t is None and c.isdigit():
            c2 = c.lstrip("0")
            if ("MS-DRG", c2) in self.catalog:
                return c2, "MS-DRG"
        return None


# ----------------------------------------------------------------------------- CSV

def _read_header(path: Path) -> tuple[dict, list[str], int]:
    """Return (metadata, column_header, number_of_lines_before_data)."""
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        rdr = csv.reader(f)
        r1 = next(rdr)
        low1 = [c.strip().lower() for c in r1]
        if "hospital_name" in low1 or "last_updated_on" in low1:
            r2 = next(rdr)
            r3 = next(rdr)
            meta = {k.strip().lower(): v for k, v in zip(r1, r2)}
            return meta, [c.strip() for c in r3], 3
        return {}, [c.strip() for c in r1], 1


def _first(cols: dict[str, int], *names: str) -> int | None:
    for n in names:
        if n in cols:
            return cols[n]
    return None


def parse_csv(path: Path, hospital_id: str, matcher: CodeMatcher, source_name: str) -> tuple[pd.DataFrame, ParseStats]:
    stats = ParseStats(hospital_id, source_name, path.stat().st_size)
    meta, header, skip = _read_header(path)
    stats.template_version = meta.get("version")
    stats.last_updated_on = meta.get("last_updated_on")
    stats.hospital_name_in_file = meta.get("hospital_name")
    low = [h.lower() for h in header]
    cols = {h: i for i, h in reversed(list(enumerate(low)))}  # first occurrence wins
    names = [f"c{i}" for i in range(len(header))]

    code_idx = sorted(int(m.group(1)) for h in low if (m := re.fullmatch(r"code\s*\|\s*(\d+)", h)))
    code_cols = [(cols[f"code|{n}"], cols.get(f"code|{n}|type")) for n in code_idx]
    if not code_cols:
        # v1 style files: "code" / "code type" or "cpt/hcpcs" columns
        c = _first(cols, "code", "billing_code", "cpt/hcpcs", "cpt", "hcpcs")
        if c is None:
            raise ValueError(f"{source_name}: could not find a billing code column in {header[:15]}")
        code_cols = [(c, _first(cols, "code type", "code_type", "billing_code_type"))]

    tall = "payer_name" in cols
    stats.layout = "csv-tall" if tall else "csv-wide"

    con = duckdb.connect()
    con.execute("SET preserve_insertion_order=true")
    src = (f"read_csv('{path}', header=false, skip={skip}, all_varchar=true, names={names!r}, "
           "delim=',', quote='\"', escape='\"', null_padding=true, ignore_errors=true, "
           "strict_mode=false, max_line_size=10000000, parallel=true)")
    in_list = ", ".join("'" + s.replace("'", "''") + "'" for s in matcher.raw_strings)
    where = " OR ".join(f"upper(trim(c{i})) IN ({in_list})" for i, _ in code_cols)
    stats.records_scanned = con.execute(f"SELECT count(*) FROM {src}").fetchone()[0]
    df = con.execute(
        f"SELECT * FROM (SELECT row_number() OVER () AS src_row, * FROM {src}) WHERE {where}"
    ).df()
    con.close()

    if df.empty:
        stats.warnings.append("no catalog codes found")
        return pd.DataFrame(columns=OUT_COLS), stats

    # pick the catalog code for each row
    matched = []
    for rec in df[[f"c{i}" for i, _ in code_cols] + [f"c{t}" for _, t in code_cols if t is not None]].itertuples(index=False):
        rec = rec._asdict() if hasattr(rec, "_asdict") else dict(rec)
        hit = None
        for i, t in code_cols:
            hit = matcher.match(rec.get(f"c{i}"), rec.get(f"c{t}") if t is not None else None)
            if hit:
                break
        matched.append(hit)
    df["_m"] = matched
    df = df[df["_m"].notna()].copy()
    df["code"] = df["_m"].map(lambda x: x[0])
    df["code_type"] = df["_m"].map(lambda x: x[1])

    def col(name_opts, default=None):
        i = _first(cols, *name_opts)
        return df[f"c{i}"] if i is not None else default

    base = pd.DataFrame({
        "hospital_id": hospital_id,
        "source_file": source_name,
        "source_row": df["src_row"].astype("int64"),
        "description": col(["description"]),
        "code": df["code"],
        "code_type": df["code_type"],
        "setting": col(["setting"]),
        "modifiers": col(["modifiers"]),
        "gross_charge": col(["standard_charge|gross", "gross charge", "gross_charge"]),
        "discounted_cash": col(["standard_charge|discounted_cash", "discounted cash price", "discounted_cash"]),
        "min_charge": col(["standard_charge|min", "de-identified minimum negotiated charge", "min"]),
        "max_charge": col(["standard_charge|max", "de-identified maximum negotiated charge", "max"]),
    })

    if tall:
        out = base.assign(
            payer_raw=col(["payer_name"]),
            plan_raw=col(["plan_name"]),
            negotiated_dollar=col(["standard_charge|negotiated_dollar"]),
            negotiated_percentage=col(["standard_charge|negotiated_percentage"]),
            negotiated_algorithm=col(["standard_charge|negotiated_algorithm"]),
            methodology=col(["standard_charge|methodology"]),
            estimated_amount=col(["estimated_amount", "median_amount"]),
        )
    else:
        # wide: standard_charge|<payer>|<plan>|negotiated_dollar ...
        groups: dict[tuple[str, str], dict[str, int]] = {}
        for i, h in enumerate(header):
            parts = [p.strip() for p in h.split("|")]
            pl = [p.lower() for p in parts]
            if len(parts) == 4 and pl[0] == "standard_charge" and pl[3] in {
                    "negotiated_dollar", "negotiated_percentage", "negotiated_algorithm", "methodology"}:
                groups.setdefault((parts[1], parts[2]), {})[pl[3]] = i
            elif len(parts) == 3 and pl[0] in {"estimated_amount", "median_amount"}:
                groups.setdefault((parts[1], parts[2]), {})["estimated_amount"] = i
        frames = []
        for (payer, plan), g in groups.items():
            def gc(k):
                return df[f"c{g[k]}"] if k in g else None
            f = base.assign(
                payer_raw=payer, plan_raw=plan,
                negotiated_dollar=gc("negotiated_dollar"),
                negotiated_percentage=gc("negotiated_percentage"),
                negotiated_algorithm=gc("negotiated_algorithm"),
                methodology=gc("methodology"),
                estimated_amount=gc("estimated_amount"),
            )
            frames.append(f)
        out = pd.concat(frames, ignore_index=True) if frames else base.assign(
            payer_raw=None, plan_raw=None, negotiated_dollar=None, negotiated_percentage=None,
            negotiated_algorithm=None, methodology=None, estimated_amount=None)
        # drop payer columns that are empty for this item
        has_payer_val = out[["negotiated_dollar", "negotiated_percentage", "negotiated_algorithm"]].notna().any(axis=1)
        keep_cash = out.drop_duplicates(subset=["source_row"]).assign(
            payer_raw=None, plan_raw=None, negotiated_dollar=None, negotiated_percentage=None,
            negotiated_algorithm=None, methodology=None, estimated_amount=None)
        out = pd.concat([out[has_payer_val], keep_cash], ignore_index=True)

    out = _finish(out)
    stats.rows_kept = len(out)
    return out, stats


# ----------------------------------------------------------------------------- JSON

def _json_meta(path: Path) -> dict:
    import ijson
    meta = {}
    with open(path, "rb") as f:
        for prefix, event, value in ijson.parse(f):
            if prefix == "standard_charge_information" and event == "start_array":
                break
            if "." not in prefix and event in {"string", "number"}:
                meta[prefix] = value
    return meta


def parse_json(path: Path, hospital_id: str, matcher: CodeMatcher, source_name: str) -> tuple[pd.DataFrame, ParseStats]:
    import ijson
    stats = ParseStats(hospital_id, source_name, path.stat().st_size, layout="json")
    meta = _json_meta(path)
    stats.template_version = str(meta.get("version")) if meta.get("version") else None
    stats.last_updated_on = meta.get("last_updated_on")
    stats.hospital_name_in_file = meta.get("hospital_name")
    rows: list[dict] = []
    with open(path, "rb") as f:
        for idx, item in enumerate(ijson.items(f, "standard_charge_information.item", use_float=True), start=1):
            stats.records_scanned += 1
            hit = None
            for ci in item.get("code_information") or []:
                hit = matcher.match(ci.get("code"), ci.get("type"))
                if hit:
                    break
            if not hit:
                continue
            code, ctype = hit
            for sc in item.get("standard_charges") or []:
                base = dict(
                    hospital_id=hospital_id, source_file=source_name, source_row=idx,
                    description=item.get("description"), code=code, code_type=ctype,
                    setting=sc.get("setting"), modifiers=",".join(sc.get("modifier_code") or []) or None,
                    gross_charge=sc.get("gross_charge"), discounted_cash=sc.get("discounted_cash"),
                    min_charge=sc.get("minimum"), max_charge=sc.get("maximum"),
                )
                payers = sc.get("payers_information") or []
                rows.append({**base, "payer_raw": None, "plan_raw": None})
                for p in payers:
                    rows.append({**base,
                                 "payer_raw": p.get("payer_name"), "plan_raw": p.get("plan_name"),
                                 "negotiated_dollar": p.get("standard_charge_dollar"),
                                 "negotiated_percentage": p.get("standard_charge_percentage"),
                                 "negotiated_algorithm": p.get("standard_charge_algorithm"),
                                 "methodology": p.get("methodology"),
                                 "estimated_amount": p.get("estimated_amount", p.get("median_amount"))})
    out = _finish(pd.DataFrame(rows, columns=OUT_COLS)) if rows else pd.DataFrame(columns=OUT_COLS)
    stats.rows_kept = len(out)
    return out, stats


# ----------------------------------------------------------------------------- shared

def _finish(out: pd.DataFrame) -> pd.DataFrame:
    for c in OUT_COLS:
        if c not in out.columns:
            out[c] = None
    out = out[OUT_COLS].copy()
    for c in ["gross_charge", "discounted_cash", "min_charge", "max_charge", "negotiated_dollar",
              "negotiated_percentage", "estimated_amount"]:
        out[c] = out[c].map(to_float).astype("float64")
    for c in ["description", "setting", "modifiers", "payer_raw", "plan_raw", "negotiated_algorithm", "methodology"]:
        out[c] = out[c].map(lambda v: None if v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() == "" else str(v).strip())
    out["setting"] = out["setting"].str.lower()
    out["methodology"] = out["methodology"].str.lower()
    out["payer"] = out["payer_raw"].map(canonical_payer)
    # a row with no price at all is noise
    priced = out[["gross_charge", "discounted_cash", "negotiated_dollar", "negotiated_percentage", "estimated_amount"]].notna().any(axis=1)
    return out[priced | out["negotiated_algorithm"].notna()].reset_index(drop=True)


def parse_file(path: Path, hospital_id: str, matcher: CodeMatcher, source_name: str) -> tuple[pd.DataFrame, ParseStats]:
    from .download import sniff
    kind = sniff(path)
    if kind == "json":
        return parse_json(path, hospital_id, matcher, source_name)
    return parse_csv(path, hospital_id, matcher, source_name)
