import hashlib
import json

import pytest

from claim_intel.schema import FIELDS, validate
from claim_intel.scoring import load_model
from tests.conftest import ROOT

METRICS = json.loads((ROOT / "models" / "metrics.json").read_text())


def test_model_was_trained_on_the_current_dataset():
    digest = hashlib.sha256((ROOT / "data" / "claims.csv").read_bytes()).hexdigest()[:16]
    assert METRICS["data_sha256"] == digest, "data/claims.csv changed: run python -m claim_intel.training"
    assert load_model().spec["version"].endswith(digest)


def test_pure_python_scorer_matches_xgboost_on_every_claim():
    pd = pytest.importorskip("pandas")
    pytest.importorskip("xgboost")
    import numpy as np
    from claim_intel.scoring import build_vector
    from claim_intel.training import fit, load_claims

    df, X, y = load_claims()
    params = {k: METRICS["params"][k] for k in ("max_depth", "n_estimators", "min_child_weight", "reg_lambda")}
    reference = fit(X, y, params).predict_proba(X)[:, 1]
    model = load_model()
    mine = np.array([model.probability(validate(c)) for c in df[[f["key"] for f in FIELDS]].to_dict("records")])
    assert np.abs(mine - reference).max() < 1e-5


def test_reported_metrics_are_sane_and_self_consistent():
    assert METRICS["claims"] == 1000 and 0.2 < METRICS["base_rate"] < 0.3
    low, high = METRICS["roc_auc_95ci"]
    assert low < METRICS["roc_auc"] < high and METRICS["roc_auc"] > 0.7
    assert METRICS["brier"] < METRICS["brier_baseline"], "the model must beat predicting the base rate"
    bands = {b["band"]: b for b in METRICS["band_table"]}
    assert sum(b["claims"] for b in bands.values()) == METRICS["claims"]
    assert bands["HIGH"]["fraud_rate"] > 2 * bands["LOW"]["fraud_rate"]
    caps = METRICS["review_capacity"]
    assert [c["recall"] for c in caps] == sorted(c["recall"] for c in caps)
    assert all(c["lift"] > 1 for c in caps)


def test_calibration_is_reasonable():
    for row in METRICS["calibration"]:
        if row["claims"] >= 30:
            assert abs(row["predicted"] - row["observed"]) < 0.12, row


def test_ablations_support_the_documented_decisions():
    a = {r["variant"]: r["roc_auc"] for r in METRICS["ablations"]}
    final = a["Final model (18 intake fields)"]
    assert a["+ age and sex (excluded on purpose)"] <= final + 0.01      # protected attributes do not help
    assert a["- damage severity"] < final - 0.1                          # severity carries the signal
    assert abs(a["Damage severity only"] - final) < 0.03
    assert a["+ hobbies (excluded on purpose)"] > final + 0.05           # the temptation that was declined


def test_model_json_is_plain_data_not_code():
    spec = json.loads((ROOT / "models" / "model.json").read_text())
    assert {"trees", "features", "base_margin", "baseline", "bands", "train_range", "schema", "examples", "card"} <= set(spec)
    assert not list((ROOT / "models").glob("*.pkl")), "pickles are not needed and are unsafe to load"
