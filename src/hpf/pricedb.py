"""Query layer over the normalized price table (DuckDB over Parquet, read-only).

`DATABASE_URL` support for Postgres is in `hpf.rag.store`; prices stay in DuckDB because a
columnar engine over Parquet is the right tool for analytical lookups on millions of rows.
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import duckdb

from . import config


@dataclass
class PriceRow:
    hospital_id: str
    hospital_name: str
    code: str
    code_type: str
    description: str | None
    setting: str | None
    payer: str | None
    plan: str | None
    amount: float | None
    amount_kind: str           # negotiated | derived_from_percentage | cash | gross
    methodology: str | None
    source_file: str
    source_row: int

    def citation(self) -> str:
        return f"{self.source_file}, data row {self.source_row}"


class PriceDB:
    def __init__(self, parquet: Path | None = None):
        self.parquet = Path(parquet or config.PRICES_PARQUET)
        self._lock = threading.Lock()
        self.con = duckdb.connect(":memory:")
        self.con.execute("SET threads=2")
        if self.parquet.exists():
            self.con.execute(f"CREATE VIEW prices AS SELECT * FROM read_parquet('{self.parquet}')")
        else:  # empty schema so the app still starts
            self.con.execute("""CREATE TABLE prices(hospital_id VARCHAR, source_file VARCHAR, source_row BIGINT,
                description VARCHAR, code VARCHAR, code_type VARCHAR, setting VARCHAR, modifiers VARCHAR,
                gross_charge DOUBLE, discounted_cash DOUBLE, min_charge DOUBLE, max_charge DOUBLE,
                payer_raw VARCHAR, plan_raw VARCHAR, payer VARCHAR, negotiated_dollar DOUBLE,
                negotiated_percentage DOUBLE, negotiated_algorithm VARCHAR, methodology VARCHAR,
                estimated_amount DOUBLE)""")
        names = {h["id"]: h["name"] for h in config.hospitals()}
        self.con.execute("CREATE TABLE hospitals(hospital_id VARCHAR, hospital_name VARCHAR)")
        self.con.executemany("INSERT INTO hospitals VALUES (?, ?)", list(names.items()))

    def q(self, sql: str, params: list | None = None) -> list[dict]:
        with self._lock:
            cur = self.con.execute(sql, params or [])
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]

    # ------------------------------------------------------------------ catalog-ish lookups
    def hospitals(self) -> list[dict]:
        return self.q("""SELECT h.hospital_id, h.hospital_name, count(p.code) AS rows,
                                count(DISTINCT p.code) AS codes, count(DISTINCT p.payer) AS payers
                         FROM hospitals h LEFT JOIN prices p USING (hospital_id)
                         GROUP BY ALL ORDER BY h.hospital_name""")

    def payers(self, hospital_id: str | None = None) -> list[dict]:
        return self.q("""SELECT payer, count(*) AS rows, count(DISTINCT hospital_id) AS hospitals
                         FROM prices WHERE payer IS NOT NULL AND (? IS NULL OR hospital_id = ?)
                         GROUP BY payer ORDER BY rows DESC""", [hospital_id, hospital_id])

    def resolve_payer(self, text: str | None) -> str | None:
        if not text:
            return None
        from .ingest.normalize import canonical_payer
        canon = canonical_payer(text)
        known = {r["payer"] for r in self.payers()}
        if canon in known:
            return canon
        t = text.lower()
        return next((k for k in known if t in k.lower()), canon)

    def resolve_hospitals(self, ids_or_names: list[str] | None) -> list[str] | None:
        if not ids_or_names:
            return None
        out = []
        for x in ids_or_names:
            xl = x.lower().strip()
            for h in config.hospitals():
                words = re.findall(r"[a-z]+", h["name"].lower()) + [h["id"]] + re.findall(r"[a-z]+", h["system"].lower())
                if xl == h["id"] or xl in h["name"].lower() or xl in h["system"].lower() or any(
                        w == xl for w in words if len(w) > 4):
                    out.append(h["id"])
        return sorted(set(out)) or None

    # ------------------------------------------------------------------ prices
    def price_summary(self, code: str, payer: str | None = None, hospital_ids: list[str] | None = None,
                      setting: str | None = None, plan_contains: str | None = None) -> list[dict]:
        """One line per hospital: gross, cash, payer's negotiated price range, with citations.

        Hospital files list several line items per code (left/right side, professional fee, ...).
        We use the facility line: professional-component rows (modifier 26) are excluded and, per
        contract, the largest line item is taken. Then we summarise across the payer's contracts.
        Outpatient (or "both") rates are used for CPT/HCPCS codes and inpatient rates for DRGs.
        """
        payer = self.resolve_payer(payer) if payer else None
        rows = self.q("""
            WITH base AS (
              SELECT p.*, h.hospital_name,
                     coalesce(p.negotiated_dollar,
                              CASE WHEN p.negotiated_percentage IS NOT NULL AND p.gross_charge IS NOT NULL
                                   THEN round(p.negotiated_percentage / 100.0 * p.gross_charge, 2) END) AS neg_amt,
                     p.negotiated_dollar IS NULL AND p.negotiated_percentage IS NOT NULL AS neg_derived
              FROM prices p JOIN hospitals h USING (hospital_id)
              WHERE p.code = ? AND (? IS NULL OR p.hospital_id IN (SELECT unnest(?::VARCHAR[])))
                AND coalesce(p.modifiers, '') NOT LIKE '%26%'
                AND (p.setting IS NULL OR p.setting = 'both' OR p.setting =
                     coalesce(?, CASE WHEN p.code_type = 'MS-DRG' THEN 'inpatient' ELSE 'outpatient' END))
            ), line AS (   -- the facility line item: highest gross charge
              SELECT *, row_number() OVER (PARTITION BY hospital_id ORDER BY gross_charge DESC NULLS LAST,
                                           discounted_cash DESC NULLS LAST, source_row) AS rk
              FROM base WHERE gross_charge IS NOT NULL OR discounted_cash IS NOT NULL
            ), chg AS (
              SELECT b.hospital_id, any_value(b.hospital_name) AS hospital_name,
                     coalesce(any_value(l.description), any_value(b.description)) AS description, any_value(l.gross_charge) AS gross_charge,
                     any_value(l.discounted_cash) AS cash_price, min(b.min_charge) AS deidentified_min,
                     max(b.max_charge) AS deidentified_max, coalesce(any_value(l.source_file), any_value(b.source_file)) AS source_file,
                     coalesce(any_value(l.source_row), min(b.source_row)) AS first_row, count(DISTINCT b.payer) AS payer_count
              FROM base b LEFT JOIN (SELECT * FROM line WHERE rk = 1) l USING (hospital_id)
              GROUP BY b.hospital_id
            ), hmed AS (   -- all payers' rates for this code at this hospital, for an outlier floor
              SELECT hospital_id, median(neg_amt) AS med FROM base WHERE neg_amt > 0 GROUP BY hospital_id
            ), per_contract AS (
              SELECT hospital_id, plan_raw, max(neg_amt) AS amt, bool_or(neg_derived) AS derived,
                     arg_max(source_row, neg_amt) AS row
              FROM base JOIN hmed USING (hospital_id)
              -- drop implausible rates (e.g. a relative weight or per-unit factor stored as dollars)
              WHERE ? IS NOT NULL AND payer = ? AND neg_amt IS NOT NULL AND neg_amt >= 0.1 * hmed.med
                AND (? IS NULL OR plan_raw ILIKE '%' || ? || '%')
              GROUP BY hospital_id, plan_raw
            ), neg AS (
              SELECT hospital_id, min(amt) AS payer_low, median(amt) AS payer_median, max(amt) AS payer_high,
                     count(*) AS payer_rows, bool_or(derived) AS any_derived,
                     arg_min(row, abs(amt - (SELECT median(amt) FROM per_contract pc2
                                             WHERE pc2.hospital_id = per_contract.hospital_id))) AS payer_row_mid,
                     string_agg(DISTINCT plan_raw, '; ') AS plans
              FROM per_contract GROUP BY hospital_id
            )
            SELECT chg.*, neg.payer_low, neg.payer_median, neg.payer_high, neg.payer_rows, neg.any_derived,
                   neg.payer_row_mid, neg.plans
            FROM chg LEFT JOIN neg USING (hospital_id)
            ORDER BY coalesce(neg.payer_median, chg.cash_price, chg.gross_charge) NULLS LAST
        """, [code, hospital_ids, hospital_ids, setting, payer, payer, plan_contains, plan_contains])
        for r in rows:
            r["payer"] = payer
            r["citation"] = f"{r['source_file']}, data row {r['first_row']}"
            if r.get("payer_row_mid"):
                r["payer_citation"] = f"{r['source_file']}, data row {r['payer_row_mid']}"
            for k in list(r):
                if isinstance(r[k], float):
                    r[k] = round(r[k], 2)
        return rows

    def negotiated_rows(self, code: str, hospital_id: str, payer: str, limit: int = 50) -> list[dict]:
        payer = self.resolve_payer(payer)
        return self.q("""SELECT plan_raw AS plan, setting, negotiated_dollar, negotiated_percentage,
                                negotiated_algorithm, methodology, gross_charge, source_file, source_row
                         FROM prices WHERE code = ? AND hospital_id = ? AND payer = ?
                         ORDER BY negotiated_dollar NULLS LAST LIMIT ?""", [code, hospital_id, payer, limit])

    def allowed_amount(self, code: str, hospital_id: str, payer: str, plan_contains: str | None = None) -> dict | None:
        """Typical in-network allowed amount for one payer at one hospital (median over plans)."""
        s = self.price_summary(code, payer=payer, hospital_ids=[hospital_id], plan_contains=plan_contains)
        if not s or s[0].get("payer_median") is None:
            if plan_contains:
                return self.allowed_amount(code, hospital_id, payer)
            return None
        r = s[0]
        return {"amount": r["payer_median"], "low": r["payer_low"], "high": r["payer_high"],
                "rows": r["payer_rows"], "citation": r.get("payer_citation") or r["citation"],
                "derived_from_percentage": bool(r["any_derived"]), "hospital_name": r["hospital_name"],
                "description": r["description"], "plans": r["plans"]}

    def stats(self) -> dict:
        return self.q("""SELECT count(*) AS rows, count(DISTINCT hospital_id) AS hospitals,
                                count(DISTINCT code) AS codes, count(DISTINCT payer) AS payers FROM prices""")[0]


@lru_cache
def get_db() -> PriceDB:
    return PriceDB()
