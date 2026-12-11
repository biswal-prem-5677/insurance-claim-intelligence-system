from pathlib import Path

import pandas as pd

PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"


def load(name):
    return pd.read_csv(PROCESSED / f"insurance_claims_{name}.csv")


def test_all_datasets_have_the_same_1000_claims():
    cleaned, graph, features = load("cleaned"), load("graph_dataset"), load("feature_engineered")
    assert len(cleaned) == len(graph) == len(features) == 1000
    assert (cleaned["policy_number"].values == graph["policy_number"].values).all()


def test_policy_numbers_are_unique():
    assert not load("graph_dataset")["policy_number"].duplicated().any()


def test_cleaned_file_is_standardised_and_graph_file_is_in_dollars():
    cleaned, graph = load("cleaned"), load("graph_dataset")
    assert abs(cleaned["total_claim_amount"].mean()) < 1e-6          # z-scored
    assert 40_000 < graph["total_claim_amount"].mean() < 70_000     # real dollars
    assert cleaned["total_claim_amount"].abs().max() < 10           # no raw-dollar outliers


def test_fraud_rate_is_plausible_and_target_is_binary():
    y = load("graph_dataset")["fraud_reported"]
    assert set(y.unique()) <= {0, 1}
    assert 0.2 < y.mean() < 0.3
