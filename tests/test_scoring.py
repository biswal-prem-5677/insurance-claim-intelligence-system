import copy
import math

import pytest

from claim_intel.schema import CHOICE_VALUES, EXAMPLES, ValidationError, validate
from claim_intel.scoring import build_vector, feature_names, load_model, score_claim


@pytest.fixture(scope="module")
def model():
    return load_model()


def test_feature_vector_matches_the_names(model):
    vec = build_vector(validate(EXAMPLES["Routine claim"]))
    assert len(vec) == len(feature_names()) == len(model.spec["features"])


def test_derived_features_are_computed_correctly():
    c = validate(EXAMPLES["Major-damage claim"])
    names, vec = feature_names(), build_vector(c)
    get = lambda n: vec[names.index(n)]
    total = c["injury_claim"] + c["property_claim"] + c["vehicle_claim"]
    assert get("total_claim") == total
    assert get("claim_to_premium") == pytest.approx(total / c["policy_annual_premium"])
    assert get("vehicle_share") + get("injury_share") < 1 + 1e-9
    assert sum(get(f"incident_severity={v}") for v in CHOICE_VALUES["incident_severity"]) == 1


@pytest.mark.parametrize("name", list(EXAMPLES))
def test_probability_is_valid_and_deterministic(model, name):
    c = validate(EXAMPLES[name])
    p = model.probability(c)
    assert 0 < p < 1 and math.isfinite(p) and p == model.probability(c)


@pytest.mark.parametrize("name", list(EXAMPLES))
def test_major_damage_is_scored_higher_than_other_severities(model, name):
    """The one relationship the data supports strongly: Major Damage claims are fraud ~60% of the time, others ~10%."""
    base = EXAMPLES[name]
    p = {sev: model.probability(validate({**base, "incident_severity": sev})) for sev in CHOICE_VALUES["incident_severity"]}
    others = [v for k, v in p.items() if k != "Major Damage"]
    assert p["Major Damage"] > max(others) + 0.15 and p["Major Damage"] >= model.bands["high"] > max(others)


def test_the_top_driver_of_a_major_damage_claim_is_severity():
    r = score_claim(EXAMPLES["Major-damage claim"])
    assert r["band"] == "HIGH" and r["drivers"][0]["label"] == "Damage severity" and r["drivers"][0]["delta"] > 0.2
    assert r["drivers"][0]["value"] == "Major"


def test_result_structure(model):
    r = score_claim(EXAMPLES["Routine claim"], model)
    assert set(r) == {"probability", "band", "base_rate", "drivers", "warnings", "model_version"}
    assert r["band"] in {"LOW", "HIGH"} and r["band"] == ("HIGH" if r["probability"] >= model.bands["high"] else "LOW")
    assert all(set(d) == {"fields", "label", "value", "delta"} and math.isfinite(d["delta"]) for d in r["drivers"])
    assert [abs(d["delta"]) for d in r["drivers"]] == sorted((abs(d["delta"]) for d in r["drivers"]), reverse=True)


def test_scoring_does_not_mutate_its_input():
    raw = copy.deepcopy(EXAMPLES["Routine claim"])
    before = copy.deepcopy(raw)
    score_claim(raw)
    assert raw == before


def test_a_typical_claim_has_no_drivers(model):
    """Occlusion against the baseline: a claim equal to the baseline moves nothing."""
    baseline = {k: (int(v) if isinstance(v, float) and v.is_integer() and k not in ("policy_annual_premium", "injury_claim", "property_claim", "vehicle_claim") else v)
                for k, v in model.baseline.items()}
    p = model.probability(baseline)
    assert all(abs(d["delta"]) < 1e-12 for d in model.drivers(baseline, p))


def test_out_of_range_inputs_trigger_a_warning():
    r = score_claim({**EXAMPLES["Routine claim"], "auto_year": 2031})
    assert len(r["warnings"]) == 1 and "Vehicle model year" in r["warnings"][0]
    assert score_claim(EXAMPLES["Routine claim"])["warnings"] == []


def test_invalid_claims_raise():
    with pytest.raises(ValidationError):
        score_claim({"policy_state": "OH"})


def test_model_rejects_a_mismatched_feature_set(model):
    from claim_intel.scoring import Model
    with pytest.raises(ValueError):
        Model({**model.spec, "features": model.spec["features"][:-1]})
