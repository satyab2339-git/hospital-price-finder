import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Tests run offline: hashing embedder, and a private copy of the committed data so nothing in
# data/ is modified. Set before any hpf module is imported.
os.environ.setdefault("HPF_EMBEDDER", "hash")
_TMP = Path(tempfile.mkdtemp(prefix="hpf-test-"))
os.environ.setdefault("HPF_DATA_DIR", str(_TMP))
os.environ.setdefault("HPF_LIMIT_FILE", str(_TMP / "usage.json"))
for k in ("GROQ_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
    os.environ.pop(k, None)
if (ROOT / "data" / "prices.parquet").exists():
    shutil.copy(ROOT / "data" / "prices.parquet", _TMP / "prices.parquet")
if (ROOT / "data" / "plans").exists():
    shutil.copytree(ROOT / "data" / "plans", _TMP / "plans", dirs_exist_ok=True)

HAS_DATA = (_TMP / "prices.parquet").exists() and (_TMP / "plans").exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="committed data/ not present")


@pytest.fixture(scope="session")
def index_built() -> Path:
    if not HAS_DATA:
        pytest.skip("committed data/ not present")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_index.py")], check=True, env=os.environ.copy(),
                   capture_output=True)
    return _TMP / "index"

META1 = 'hospital_name,last_updated_on,version,hospital_location,hospital_address,license_number|TX,"To the best of its knowledge and belief, the hospital has included all applicable standard charge information"\n'
META2 = 'Test Hospital,2026-07-01,2.2.0,Test Hospital,"1 Main St, Dallas, TX",123,true\n'


@pytest.fixture
def tall_csv(tmp_path: Path) -> Path:
    hdr = ("description,code|1,code|1|type,code|2,code|2|type,modifiers,setting,drug_unit_of_measurement,"
           "drug_type_of_measurement,standard_charge|gross,standard_charge|discounted_cash,payer_name,plan_name,"
           "standard_charge|negotiated_dollar,standard_charge|negotiated_percentage,standard_charge|negotiated_algorithm,"
           "estimated_amount,standard_charge|methodology,standard_charge|min,standard_charge|max,additional_generic_notes\n")
    rows = [
        'MRI KNEE WO CONTRAST,1234567,CDM,73721,CPT,,outpatient,,,"3,100.00",1550,BCBS TX,PPO,1200.50,,,,fee schedule,800,2000,\n',
        'MRI KNEE WO CONTRAST,1234567,CDM,73721,CPT,,outpatient,,,3100,1550,Aetna,Open Access,980,,,,fee schedule,800,2000,\n',
        'SOMETHING ELSE,999,CDM,99999,CPT,,outpatient,,,10,5,Aetna,PPO,4,,,,fee schedule,1,9,\n',
        'JOINT REPLACEMENT,0470,MS-DRG,,,,inpatient,,,90000,45000,UnitedHealthcare,Choice Plus,,,"per diem, see contract",,case rate,30000,60000,\n',
    ]
    p = tmp_path / "tall.csv"
    p.write_text(META1 + META2 + hdr + "".join(rows))
    return p


@pytest.fixture
def wide_csv(tmp_path: Path) -> Path:
    hdr = ("description,code|1,code|1|type,setting,standard_charge|gross,standard_charge|discounted_cash,"
           "standard_charge|Cigna|OAP|negotiated_dollar,standard_charge|Cigna|OAP|negotiated_percentage,"
           "standard_charge|Cigna|OAP|methodology,standard_charge|Blue Cross|HMO|negotiated_dollar,"
           "standard_charge|Blue Cross|HMO|methodology,standard_charge|min,standard_charge|max\n")
    rows = [
        "CT HEAD WO,70450,CPT,outpatient,2400,1200,700,,fee schedule,,,500,900\n",
        "COLONOSCOPY,45378,CPT,outpatient,5000,2500,,,,1800,case rate,1500,2600\n",
        "OTHER,11111,CPT,outpatient,1,1,1,,fee schedule,,,1,1\n",
    ]
    p = tmp_path / "wide.csv"
    p.write_text(META1 + META2 + hdr + "".join(rows))
    return p


@pytest.fixture
def mrf_json(tmp_path: Path) -> Path:
    doc = {
        "hospital_name": "JSON Hospital", "last_updated_on": "2026-06-01", "version": "2.0.0",
        "standard_charge_information": [
            {"description": "Echo complete", "code_information": [{"code": "93306", "type": "CPT"}],
             "standard_charges": [{"setting": "outpatient", "gross_charge": 4000, "discounted_cash": 2000,
                                   "minimum": 900, "maximum": 3000,
                                   "payers_information": [
                                       {"payer_name": "Aetna", "plan_name": "Choice POS II", "standard_charge_dollar": 1100, "methodology": "fee schedule"},
                                       {"payer_name": "Humana Gold", "plan_name": "MA HMO", "standard_charge_percentage": 45, "methodology": "percent of total billed charges"}]}]},
            {"description": "Not in catalog", "code_information": [{"code": "00000", "type": "CPT"}],
             "standard_charges": [{"setting": "outpatient", "gross_charge": 1}]},
        ],
    }
    p = tmp_path / "f.json"
    p.write_text(json.dumps(doc))
    return p
