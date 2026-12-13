import pandas as pd
import pytest

from claim_intel import graph
from tests.conftest import ROOT


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(ROOT / "data" / "claims.csv")


def test_graph_has_the_documented_size(df):
    g = graph.build_graph(df)
    assert (g.number_of_nodes(), g.number_of_edges()) == (2608, 3000)
    kinds = pd.Series([a["kind"] for _, a in g.nodes(data=True)]).value_counts().to_dict()
    assert kinds == {"zip": 995, "policy": 1000, "vehicle": 564, "location": 49}
    assert sum(a.get("fraud", 0) for _, a in g.nodes(data=True)) == int(df["fraud_reported"].sum())


def test_every_claim_links_to_one_entity_of_each_kind(df):
    g = graph.build_graph(df)
    for n, a in g.nodes(data=True):
        if a["kind"] == "policy":
            assert sorted(g.nodes[m]["kind"] for m in g[n]) == ["location", "vehicle", "zip"]


def test_exported_layout_is_complete_and_bounded(df):
    sample = df.head(120)
    data = graph.export_graph(graph.build_graph(sample), iterations=3)
    n = len(data["nodes"])
    assert data["counts"]["nodes"] == n and data["counts"]["edges"] == len(data["edges"])
    assert all(0 <= v["x"] <= 1000 and 0 <= v["y"] <= 1000 for v in data["nodes"])
    assert all(0 <= a < n and 0 <= b < n for a, b in data["edges"])
    assert sum(v.get("f", 0) for v in data["nodes"]) == int(sample["fraud_reported"].sum())


def test_binomial_tail_known_values():
    assert graph.binomial_tail(5, 5, 0.5) == pytest.approx(1 / 32)
    assert graph.binomial_tail(0, 10, 0.3) == pytest.approx(1.0)
    assert graph.binomial_tail(10, 10, 0.3) == pytest.approx(0.3**10)
    tails = [graph.binomial_tail(k, 12, 0.25) for k in range(13)]
    assert tails == sorted(tails, reverse=True)


def test_benjamini_hochberg_known_example_and_properties():
    assert graph.benjamini_hochberg([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.02, 0.04, 0.04, 0.02])
    p = [0.2, 0.001, 0.5, 0.03]
    q = graph.benjamini_hochberg(p)
    assert all(qi >= pi - 1e-12 for pi, qi in zip(p, q)) and all(qi <= 1 for qi in q)


def test_no_lead_is_significant_on_the_real_data(df):
    leads = graph.investigation_leads(df)
    assert leads["significant"] == 0 and leads["entities_tested"]["zip"] == 0
    assert all(0 <= r["p"] <= 1 and r["q"] >= r["p"] for r in leads["leads"])
    assert [r["p"] for r in leads["leads"]] == sorted(r["p"] for r in leads["leads"])


def test_a_planted_hotspot_is_detected():
    """The lead detector must be able to find something real, not just report 'nothing'."""
    import random
    rng = random.Random(0)
    rows = [{"location_id": f"L{i % 20}", "vehicle_id": f"V{i}", "zip_id": i, "fraud_reported": int(rng.random() < 0.10)} for i in range(400)]
    rows += [{"location_id": "HOTSPOT", "vehicle_id": f"H{i}", "zip_id": 9000 + i, "fraud_reported": 1} for i in range(15)]
    leads = graph.investigation_leads(pd.DataFrame(rows))
    top = leads["leads"][0]
    assert top["id"] == "l:HOTSPOT" and top["significant"] and leads["significant"] >= 1
    assert sum(r["significant"] for r in leads["leads"] if r["id"] != "l:HOTSPOT") == 0, "random locations must not be flagged"
