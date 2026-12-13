"""Write eval/gold/price_questions.yaml: plain-language price questions, each with the SQL that
computes its correct answer straight from data/prices.parquet. The SQL is run again at eval time,
so the gold answers follow the data when hospitals publish new files.

Definitions used in the SQL (documented in the README):
- facility line: the code's row with the highest gross charge at that hospital, excluding
  professional-component rows (modifier 26), outpatient or "both" setting for CPT/HCPCS and
  inpatient for MS-DRG;
- insurer rate: for each of the insurer's contracts (plan names), the highest negotiated amount
  for the code; then the median over contracts, after dropping amounts below 10% of the median of
  all insurers' rates for that code at that hospital.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import duckdb
import yaml

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "prices.parquet"

PROCEDURES = [  # plain words a person would use -> catalog code
    ("a knee MRI", "73721"), ("a CT scan of the head", "70450"), ("a chest x-ray", "71046"),
    ("a lower back MRI", "72148"), ("a CT of the abdomen and pelvis with contrast", "74177"),
    ("a screening mammogram", "77067"), ("an abdominal ultrasound", "76700"), ("an echocardiogram", "93306"),
    ("an EKG", "93000"), ("a diagnostic colonoscopy", "45378"), ("a colonoscopy with polyp removal", "45385"),
    ("gallbladder removal surgery", "47562"), ("a knee arthroscopy for a torn meniscus", "29881"),
    ("cataract surgery", "66984"), ("a lipid panel", "80061"), ("a complete blood count", "85025"),
    ("a hip or knee replacement hospital stay", "470"), ("a normal vaginal delivery hospital stay", "807"),
    ("a C-section hospital stay", "766"), ("an upper endoscopy", "43235"), ("a sleep study", "95810"),
    ("a brain MRI", "70551"), ("a bone density scan", "77080"), ("a physical therapy evaluation", "97161"),
]
HOSPITAL_NAMES = {"parkland": "Parkland", "utsw": "UT Southwestern", "thr_dallas": "Texas Health Presbyterian Dallas",
                  "bumc": "Baylor University Medical Center", "methodist_dallas": "Methodist Dallas",
                  "medical_city_dallas": "Medical City Dallas"}
PAYERS = ["Aetna", "Blue Cross Blue Shield of Texas", "Cigna", "UnitedHealthcare"]


def setting_filter(code: str) -> str:
    s = "inpatient" if code.isdigit() and len(code) <= 3 else "outpatient"
    return f"(setting IS NULL OR setting = 'both' OR setting = '{s}')"


def facility_sql(code: str, hid: str, col: str) -> str:
    return f"""SELECT {col} FROM prices
WHERE code = '{code}' AND hospital_id = '{hid}' AND coalesce(modifiers, '') NOT LIKE '%26%'
  AND {setting_filter(code)} AND (gross_charge IS NOT NULL OR discounted_cash IS NOT NULL)
ORDER BY gross_charge DESC NULLS LAST, discounted_cash DESC NULLS LAST, source_row LIMIT 1"""


def cheapest_cash_sql(code: str) -> str:
    return f"""WITH f AS (
  SELECT hospital_id, discounted_cash,
         row_number() OVER (PARTITION BY hospital_id ORDER BY gross_charge DESC NULLS LAST,
                            discounted_cash DESC NULLS LAST, source_row) AS rk
  FROM prices WHERE code = '{code}' AND coalesce(modifiers, '') NOT LIKE '%26%' AND {setting_filter(code)}
    AND (gross_charge IS NOT NULL OR discounted_cash IS NOT NULL))
SELECT hospital_id FROM f WHERE rk = 1 AND discounted_cash IS NOT NULL ORDER BY discounted_cash LIMIT 1"""


def payer_median_sql(code: str, hid: str, payer: str) -> str:
    return f"""WITH b AS (
  SELECT plan_raw, payer, coalesce(negotiated_dollar, negotiated_percentage / 100.0 * gross_charge) AS amt
  FROM prices WHERE code = '{code}' AND hospital_id = '{hid}' AND coalesce(modifiers, '') NOT LIKE '%26%'
    AND {setting_filter(code)}),
floor AS (SELECT 0.1 * median(amt) AS f FROM b WHERE amt > 0),
c AS (SELECT plan_raw, max(amt) AS amt FROM b, floor
      WHERE payer = '{payer}' AND amt IS NOT NULL AND amt >= floor.f GROUP BY plan_raw)
SELECT median(amt) FROM c"""


def main() -> int:
    con = duckdb.connect()
    con.execute(f"CREATE VIEW prices AS SELECT * FROM read_parquet('{PARQUET}')")
    rnd = random.Random(7)
    items = []
    hids = list(HOSPITAL_NAMES)
    for phrase, code in PROCEDURES:
        rnd.shuffle(hids)
        # 1) cash price at one hospital
        for hid in hids:
            v = con.execute(facility_sql(code, hid, "discounted_cash")).fetchone()
            if v and v[0] is not None:
                items.append({"id": f"cash-{code}-{hid}", "type": "cash_price", "code": code, "hospital": hid,
                              "question": f"What is the cash price for {phrase} at {HOSPITAL_NAMES[hid]}?",
                              "sql": facility_sql(code, hid, "discounted_cash")})
                break
        # 2) insurer's negotiated rate at another hospital
        payer = PAYERS[len(items) % len(PAYERS)]
        for hid in hids[1:]:
            v = con.execute(payer_median_sql(code, hid, payer)).fetchone()
            if v and v[0] is not None:
                items.append({"id": f"neg-{code}-{hid}", "type": "payer_median", "code": code, "hospital": hid,
                              "payer": payer,
                              "question": f"How much does {payer} pay {HOSPITAL_NAMES[hid]} for {phrase}?",
                              "sql": payer_median_sql(code, hid, payer)})
                break
        # 3) cheapest cash price across hospitals (every third procedure)
        if len(items) % 3 == 0 or code in {"45378", "70450", "73721", "470"}:
            items.append({"id": f"cheapest-{code}", "type": "cheapest_cash", "code": code,
                          "question": f"Which Dallas hospital has the lowest cash price for {phrase}?",
                          "sql": cheapest_cash_sql(code)})
    out = ROOT / "eval" / "gold" / "price_questions.yaml"
    out.write_text(yaml.safe_dump({"questions": items}, sort_keys=False, width=120))
    print(f"wrote {len(items)} questions to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
