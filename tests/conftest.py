"""Shared fixtures. Tests that write data work on a temporary copy, never on the real files."""
import shutil
import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

VALID_CLAIM = {
    "age": 35, "gender": "M", "region": "OH", "vehicle_age": 5, "annual_mileage": 12000,
    "vehicle_type": "Toyota", "collision_type": "Rear Collision", "injury_severity": "Minor",
    "claim_amount": 8000, "claim_frequency": 1, "policy_id": "POL-TEST-1",
}


@pytest.fixture()
def valid_claim():
    return dict(VALID_CLAIM)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Flask test client wired to a throw-away copy of the processed data."""
    from app import app as app_module

    data_dir = tmp_path / "processed"
    shutil.copytree(ROOT / "data" / "processed", data_dir)
    monkeypatch.setattr(app_module, "DATA_DIR", data_dir)
    monkeypatch.setattr(app_module, "INPUT_CSV", data_dir / "insurance_claims_cleaned.csv")
    monkeypatch.setattr(app_module, "GRAPH_CSV", data_dir / "insurance_claims_graph_dataset.csv")
    app_module.app.config["TESTING"] = True
    c = app_module.app.test_client()
    c.data_dir = data_dir
    return c
