import pytest

from hpf.rag.benefits import estimate_oop, parse_amount_for_individual, parse_cost_share


@pytest.mark.parametrize("text, copay, coins, ded_applies, no_charge, not_covered", [
    ("30% coinsurance", None, 0.30, True, False, False),
    ("$30 copay/visit; deductible does not apply", 30, None, False, False, False),
    ("$250 copay/visit then 20% coinsurance", 250, 0.20, True, False, False),
    ("No charge", None, None, False, True, False),
    ("No charge after deductible", None, None, True, True, False),
    ("Not covered", None, None, True, False, True),
    ("20% coinsurance for network; 50% coinsurance for out-of-network", None, 0.20, True, False, False),
])
def test_parse_cost_share(text, copay, coins, ded_applies, no_charge, not_covered):
    cs = parse_cost_share(text)
    assert cs.copay == copay
    assert cs.coinsurance == coins
    assert cs.deductible_applies is ded_applies
    assert cs.no_charge is no_charge
    assert cs.not_covered is not_covered


@pytest.mark.parametrize("text, expected", [
    ("$3,400 individual / $6,800 family", 3400),
    ("$0", 0),
    ("For network providers $8,300 individual / $16,600 family", 8300),
    ("No.", 0),
])
def test_parse_individual_amount(text, expected):
    assert parse_amount_for_individual(text) == expected


def test_estimate_deductible_then_coinsurance():
    r = estimate_oop(1000, parse_cost_share("20% coinsurance"), deductible_remaining=500, oop_remaining=None)
    assert r["patient_pays"] == 600          # 500 deductible + 20% of 500
    assert r["plan_pays"] == 400


def test_estimate_copay_skips_deductible_and_caps():
    r = estimate_oop(1000, parse_cost_share("$250 copay/visit"), deductible_remaining=3000, oop_remaining=None)
    assert r["patient_pays"] == 250
    r = estimate_oop(5000, parse_cost_share("30% coinsurance"), deductible_remaining=3000, oop_remaining=3200)
    assert r["patient_pays"] == 3200         # 3000 + 600 capped at 3200


def test_estimate_not_covered_and_small_bill():
    assert estimate_oop(400, parse_cost_share("Not covered"), 0, None)["patient_pays"] == 400
    assert estimate_oop(100, parse_cost_share("30% coinsurance"), 500, None)["patient_pays"] == 100
