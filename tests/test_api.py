import pandas as pd
import pytest


@pytest.mark.parametrize("path", ["/", "/add_claim"])
def test_pages_render(client, path):
    assert client.get(path).status_code == 200


def test_stats_are_in_real_dollars(client):
    stats = client.get("/api/stats").get_json()
    assert stats["total_claims"] == 1000
    assert 40_000 < stats["avg_claim_amount"] < 70_000
    assert stats["max_claim_amount"] > stats["avg_claim_amount"]


def test_predict_returns_a_well_formed_result(client, valid_claim):
    r = client.post("/api/predict_claim", json=valid_claim)
    body = r.get_json()
    assert r.status_code == 200 and body["success"] is True
    assert 0 <= body["fraud_probability"] <= 100
    assert body["risk_level"] in {"LOW RISK", "MEDIUM RISK", "HIGH RISK"}
    assert isinstance(body["reasons"], list) and body["reasons"]


def test_predict_is_deterministic(client, valid_claim):
    a = client.post("/api/predict_claim", json=valid_claim).get_json()
    b = client.post("/api/predict_claim", json=valid_claim).get_json()
    assert a["fraud_probability"] == b["fraud_probability"]


@pytest.mark.parametrize("payload", [{"age": "abc"}, {"claim_amount": "x"}])
def test_predict_rejects_non_numeric_input(client, payload):
    r = client.post("/api/predict_claim", json=payload)
    assert r.status_code == 400 and r.get_json()["success"] is False


def test_predict_rejects_missing_or_non_json_body(client):
    for kwargs in ({}, {"data": "not json", "content_type": "text/plain"}):
        r = client.post("/api/predict_claim", **kwargs)
        assert r.status_code == 400 and r.get_json()["success"] is False


def test_add_claim_saves_both_files_in_the_right_units(client, valid_claim):
    r = client.post("/api/add_claim", json=dict(valid_claim, claim_amount=8000))
    assert r.status_code == 200 and r.get_json()["success"] is True
    cleaned = pd.read_csv(client.data_dir / "insurance_claims_cleaned.csv")
    graph = pd.read_csv(client.data_dir / "insurance_claims_graph_dataset.csv")
    assert len(cleaned) == len(graph) == 1001
    assert graph.iloc[-1]["total_claim_amount"] == 8000                      # dollars
    assert abs(cleaned.iloc[-1]["total_claim_amount"]) < 10                  # standardised, not 8000
    assert abs(cleaned["total_claim_amount"].mean()) < 0.01                  # dataset not distorted
    stats = client.get("/api/stats").get_json()
    assert stats["total_claims"] == 1001 and stats["avg_claim_amount"] < 70_000


def test_add_claim_rejects_missing_body(client):
    r = client.post("/api/add_claim")
    assert r.status_code == 400


def test_debug_mode_is_off_by_default():
    import os
    assert os.environ.get("FLASK_DEBUG") != "1"
