import json
import logging

import pytest

from claim_intel import graph
from claim_intel.schema import EXAMPLES
from claim_intel.web import create_app
from tests.conftest import ROOT


@pytest.fixture(scope="module")
def build_dir(tmp_path_factory):
    import pandas as pd
    out = tmp_path_factory.mktemp("build")
    sample = pd.read_csv(ROOT / "data" / "claims.csv").head(80)
    (out / "graph.json").write_text(json.dumps(graph.export_graph(graph.build_graph(sample), iterations=3)))
    (out / "leads.json").write_text(json.dumps(graph.investigation_leads(sample)))
    return out


@pytest.fixture()
def client(build_dir):
    app = create_app(build_dir)
    app.config["TESTING"] = True
    return app.test_client()


@pytest.mark.parametrize("path", ["/", "/model", "/investigate", "/healthz", "/api/schema", "/api/examples", "/api/model", "/data/graph.json", "/data/leads.json"])
def test_routes_respond(client, path):
    assert client.get(path).status_code == 200


def test_healthz_reports_the_model_version(client):
    body = client.get("/healthz").get_json()
    assert body["status"] == "ok" and "+" in body["model"]


@pytest.mark.parametrize("path", ["/", "/model", "/api/schema"])
def test_security_headers(client, path):
    h = client.get(path).headers
    assert "script-src 'self'" in h["Content-Security-Policy"] and "frame-ancestors 'none'" in h["Content-Security-Policy"]
    assert h["X-Content-Type-Options"] == "nosniff" and h["X-Frame-Options"] == "DENY" and h["Referrer-Policy"] == "no-referrer"


def test_pages_contain_no_inline_scripts(client):
    for path in ("/", "/model", "/investigate"):
        assert "<script>" not in client.get(path).get_data(as_text=True), path


@pytest.mark.parametrize("name", list(EXAMPLES))
def test_score_endpoint_scores_the_examples(client, name):
    r = client.post("/api/score", json=EXAMPLES[name])
    body = r.get_json()
    assert r.status_code == 200 and 0 < body["probability"] < 1 and body["band"] in {"LOW", "HIGH"}
    assert r.headers["Cache-Control"] == "no-store"


def test_validation_errors_name_every_bad_field(client):
    r = client.post("/api/score", json={**EXAMPLES["Routine claim"], "witnesses": -1, "auto_make": "Tesla"})
    assert r.status_code == 422 and set(r.get_json()["fields"]) == {"witnesses", "auto_make"}
    assert client.post("/api/score", json={}).status_code == 422


def test_malformed_requests_are_handled(client):
    assert client.post("/api/score", data="not json", content_type="text/plain").status_code == 422
    assert client.post("/api/score", data="x" * 40_000, content_type="application/json").status_code == 413
    assert client.get("/api/score").status_code == 405


def test_data_route_only_serves_the_two_known_files(client):
    for name in ("model.json", "../models/model.json", "evil.json", "claims.csv"):
        assert client.get(f"/data/{name}").status_code == 404


def test_unknown_pages_return_404(client):
    assert client.get("/nope").status_code == 404
    assert client.get("/api/nope").get_json() == {"error": "not_found"}


def test_claim_values_are_never_logged(client, caplog):
    claim = {**EXAMPLES["Routine claim"], "vehicle_claim": 31415.92, "auto_make": "Mercedes"}
    with caplog.at_level(logging.DEBUG, logger="claim_intel"):
        assert client.post("/api/score", json=claim).status_code == 200
    assert "scored band=" in caplog.text and "31415" not in caplog.text and "Mercedes" not in caplog.text
