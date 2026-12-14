"""The evaluation scorers read answers the way a person would, whatever spaces or dashes the model used."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from common import amounts_in, mentions_amount, plain_text  # noqa: E402
from run_agent import first_hospital  # noqa: E402


def test_plain_text_folds_typographic_spaces_and_dashes():
    assert plain_text("UT Southwestern Medical‑Center") == "UT Southwestern Medical-Center"


def test_first_hospital_with_narrow_no_break_space():
    assert first_hospital("The cheapest is UT Southwestern ($310), then Methodist.") == "utsw"
    assert first_hospital("Parkland is lowest.") == "parkland"
    assert first_hospital("No hospital here.") is None


def test_amounts_with_unicode_spaces():
    assert amounts_in("$ 1,234.50 or $99") == [1234.5, 99.0]
    assert mentions_amount("about $1,235", 1234.5) and not mentions_amount("$1,300", 1234.5)
