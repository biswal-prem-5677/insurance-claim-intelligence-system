import pandas as pd
import pytest

from claim_intel.schema import BY_KEY, CHOICE_VALUES, EXAMPLES, FIELDS, ValidationError, validate
from tests.conftest import ROOT

FORBIDDEN = {"age", "insured_sex", "insured_hobbies", "insured_zip", "policy_number", "insured_education_level",
             "insured_occupation", "insured_relationship", "policy_id", "zip_id"}


@pytest.fixture()
def claim():
    return dict(EXAMPLES["Routine claim"])


@pytest.mark.parametrize("name", list(EXAMPLES))
def test_examples_are_valid_claims(name):
    assert validate(EXAMPLES[name])


def test_schema_excludes_protected_attributes_and_identifiers():
    assert FORBIDDEN.isdisjoint(BY_KEY)


def test_field_keys_are_unique_and_complete():
    keys = [f["key"] for f in FIELDS]
    assert len(keys) == len(set(keys)) == 18
    assert all(f["kind"] in {"choice", "int", "float"} for f in FIELDS)


def test_schema_matches_the_training_data():
    df = pd.read_csv(ROOT / "data" / "claims.csv")
    for f in FIELDS:
        col = df[f["key"]]
        if f["kind"] == "choice":
            assert set(col.astype(str)) <= set(CHOICE_VALUES[f["key"]]), f["key"]
        else:
            assert col.between(f["min"], f["max"]).all(), f["key"]


def test_every_field_is_required(claim):
    for key in claim:
        incomplete = {k: v for k, v in claim.items() if k != key}
        with pytest.raises(ValidationError) as e:
            validate(incomplete)
        assert list(e.value.errors) == [key]


@pytest.mark.parametrize("key,value", [("witnesses", -1), ("witnesses", 21), ("incident_hour_of_the_day", 24), ("auto_year", 3000),
                                       ("bodily_injuries", 1.5), ("injury_claim", "abc"), ("auto_make", "Tesla"), ("policy_state", "TX"),
                                       ("vehicle_claim", float("nan")), ("vehicle_claim", float("inf")), ("policy_annual_premium", "  ")])
def test_invalid_values_are_rejected_with_the_field_named(claim, key, value):
    with pytest.raises(ValidationError) as e:
        validate({**claim, key: value})
    assert key in e.value.errors


def test_zero_total_claim_is_rejected(claim):
    with pytest.raises(ValidationError):
        validate({**claim, "injury_claim": 0, "property_claim": 0, "vehicle_claim": 0})


def test_form_style_strings_are_accepted_and_cleaned(claim):
    clean = validate({**claim, "vehicle_claim": "12,500", "policy_state": " OH ", "months_as_customer": "200"})
    assert clean["vehicle_claim"] == 12500 and clean["policy_state"] == "OH" and clean["months_as_customer"] == 200
    assert isinstance(clean["months_as_customer"], int) and isinstance(clean["vehicle_claim"], float)


def test_non_dict_input_is_rejected():
    for bad in (None, [], "x", 3):
        with pytest.raises(ValidationError):
            validate(bad)


def test_all_errors_are_reported_at_once(claim):
    with pytest.raises(ValidationError) as e:
        validate({**claim, "witnesses": -1, "auto_make": "Tesla"})
    assert set(e.value.errors) == {"witnesses", "auto_make"}
