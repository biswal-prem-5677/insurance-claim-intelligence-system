import json
from pathlib import Path

import joblib

MODELS = Path(__file__).resolve().parent.parent / "models"


def test_artifacts_load_and_agree_on_feature_count():
    model = joblib.load(MODELS / "fraud_model_v2.pkl")
    scaler = joblib.load(MODELS / "scaler_v2.pkl")
    columns = joblib.load(MODELS / "feature_columns_v2.pkl")
    assert len(columns) == 18
    assert model.n_features_in_ == scaler.n_features_in_ == len(columns)


def test_model_outputs_valid_probabilities():
    import numpy as np

    model = joblib.load(MODELS / "fraud_model_v2.pkl")
    proba = model.predict_proba(np.zeros((3, model.n_features_in_)))
    assert proba.shape == (3, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_recorded_metrics_are_complete_and_sane():
    m = json.loads((MODELS / "metrics_v2.json").read_text())
    assert (m["n_train"], m["n_test"]) == (800, 200)
    t = m["test"]
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
        assert 0.0 < t[key] <= 1.0
    low, high = t["f1_95ci"]
    assert low < t["f1"] < high
    assert t["roc_auc"] > 0.7, "model should beat chance clearly"
    assert abs(m["train_test_f1_gap"]) < 0.1, "no large overfitting gap"
