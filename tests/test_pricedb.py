import pandas as pd

from hpf.ingest.parse import OUT_COLS
from hpf.pricedb import PriceDB


def _row(**kw):
    base = {c: None for c in OUT_COLS}
    base.update(hospital_id="parkland", source_file="f.csv", code="73721", code_type="CPT", setting="outpatient",
                description="MRI KNEE")
    base.update(kw)
    return base


def test_price_summary_facility_line_and_outliers(tmp_path):
    rows = [
        # facility line (highest gross) and a professional line with modifier 26
        _row(source_row=1, gross_charge=3000.0, discounted_cash=1500.0),
        _row(source_row=2, gross_charge=400.0, discounted_cash=200.0, modifiers="26"),
        _row(source_row=3, gross_charge=3000.0, payer="Aetna", plan_raw="PPO", negotiated_dollar=1200.0),
        _row(source_row=4, gross_charge=3000.0, payer="Aetna", plan_raw="HMO", negotiated_dollar=1000.0),
        _row(source_row=5, gross_charge=3000.0, payer="Aetna", plan_raw="HMO", negotiated_dollar=300.0),  # side line
        _row(source_row=6, gross_charge=3000.0, payer="Aetna", plan_raw="EPO", negotiated_dollar=2.5),    # outlier
        _row(source_row=7, gross_charge=3000.0, payer="Aetna", plan_raw="POS", negotiated_percentage=50.0),
        _row(source_row=8, payer="Aetna", plan_raw="PPO", negotiated_dollar=90.0, modifiers="26"),
    ]
    p = tmp_path / "prices.parquet"
    pd.DataFrame(rows, columns=OUT_COLS).to_parquet(p)
    db = PriceDB(p)
    (r,) = db.price_summary("73721", payer="Aetna")
    assert r["gross_charge"] == 3000.0 and r["cash_price"] == 1500.0
    assert r["citation"] == "f.csv, data row 1"
    # per contract max: PPO 1200, HMO 1000, POS 1500 (50% of gross); EPO $2.50 dropped as implausible
    assert (r["payer_low"], r["payer_median"], r["payer_high"], r["payer_rows"]) == (1000.0, 1200.0, 1500.0, 3)
    assert r["any_derived"] is True
    assert db.allowed_amount("73721", "parkland", "Aetna")["amount"] == 1200.0
