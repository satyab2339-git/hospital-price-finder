from hpf import config
from hpf.ingest.discover import match_location, parse_cms_hpt
from hpf.ingest.normalize import canonical_code, canonical_payer, to_float
from hpf.ingest.parse import CodeMatcher, parse_file

M = CodeMatcher(config.catalog_codes())


def test_tall_csv(tall_csv):
    df, st = parse_file(tall_csv, "t", M, "tall.csv")
    assert st.layout == "csv-tall" and st.records_scanned == 4 and st.template_version == "2.2.0"
    assert set(df["code"]) == {"73721", "470"}
    bc = df[df["payer"] == "Blue Cross Blue Shield of Texas"].iloc[0]
    assert bc["negotiated_dollar"] == 1200.50 and bc["gross_charge"] == 3100 and bc["source_row"] == 1
    drg = df[df["code"] == "470"].iloc[0]
    assert drg["code_type"] == "MS-DRG" and drg["negotiated_algorithm"].startswith("per diem")


def test_wide_csv(wide_csv):
    df, st = parse_file(wide_csv, "w", M, "wide.csv")
    assert st.layout == "csv-wide"
    ct = df[(df["code"] == "70450") & (df["payer"] == "Cigna")].iloc[0]
    assert ct["negotiated_dollar"] == 700 and ct["plan_raw"] == "OAP"
    colo = df[(df["code"] == "45378") & df["payer"].notna()]
    assert list(colo["payer"]) == ["Blue Cross Blue Shield of Texas"]
    # one payer-less row per item keeps the gross / cash prices
    assert df[df["payer"].isna()]["code"].nunique() == 2
    assert "11111" not in set(df["code"])


def test_json(mrf_json):
    df, st = parse_file(mrf_json, "j", M, "f.json")
    assert st.layout == "json" and st.records_scanned == 2 and st.hospital_name_in_file == "JSON Hospital"
    assert set(df["payer"].dropna()) == {"Aetna", "Humana"}
    assert df[df["payer"] == "Humana"].iloc[0]["negotiated_percentage"] == 45


def test_normalizers():
    assert canonical_payer("BCBS OF TEXAS - BLUE CHOICE PPO") == "Blue Cross Blue Shield of Texas"
    assert canonical_payer("UHC Medicare Advantage") == "UnitedHealthcare"
    assert canonical_code("0470", "MS-DRG") == "470"
    assert to_float("$1,234.50") == 1234.5 and to_float("N/A") is None


def test_cms_hpt():
    txt = ("location-name: Hosp A Dallas\nsource-page-url: https://a\nmrf-url: https://a/a.csv\n\n"
           "location-name: Hosp B Plano\nmrf-url: https://b/b.json\ncontact-name: x\n")
    blocks = parse_cms_hpt(txt)
    assert len(blocks) == 2
    assert match_location(blocks, "b plano")["mrf-url"] == "https://b/b.json"
