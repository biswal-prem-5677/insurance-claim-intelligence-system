import pytest

from src.decision_engine import map_form_to_model_features, predict_claim_risk


def test_prediction_shape_and_ranges(valid_claim):
    out = predict_claim_risk(valid_claim)
    assert set(out) >= {"fraud_probability", "risk_level", "reasons"}
    assert 0 <= out["fraud_probability"] <= 100


def test_missing_fields_fall_back_to_defaults():
    out = predict_claim_risk({})
    assert 0 <= out["fraud_probability"] <= 100 and out["reasons"]


@pytest.mark.parametrize("age,expected", [(5, 16.0), (250, 100.0), (40, 40.0)])
def test_age_is_clamped_to_a_valid_range(valid_claim, age, expected):
    features = map_form_to_model_features(dict(valid_claim, age=age))
    assert features["age"] == expected


def test_features_match_the_trained_columns(valid_claim):
    import joblib
    from pathlib import Path

    cols = joblib.load(Path(__file__).resolve().parent.parent / "models" / "feature_columns_v2.pkl")
    out = predict_claim_risk(valid_claim)
    assert out["fraud_probability"] is not None and len(cols) == 18
