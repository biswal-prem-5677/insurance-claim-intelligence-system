"""Claim network and investigation leads.

Builds the graph of claims (policies) linked to the vehicles, locations and ZIP codes they share,
lays it out once, and exports it as ``graph.json`` for the offline viewer. Also ranks entities by how
unusual their fraud rate is, with a proper significance test and multiple-testing correction.

    python -m claim_intel.graph            # writes build/graph.json and build/leads.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "claims.csv"
OUT_DIR = ROOT / "build"

ENTITY_TYPES = {"vehicle": "vehicle_id", "location": "location_id", "zip": "zip_id"}
MIN_CLAIMS_FOR_LEAD = 5
FDR_LEVEL = 0.10


def _vehicle_label(v: str) -> str:
    make, model, year = (v.split("*") + ["", "", ""])[:3]
    return f"{make} {model} ({year})"


def _location_label(v: str) -> str:
    city, _, state = v.rpartition("_")
    return f"{city.replace('_', ' ')}, {state.upper()}"


LABELS = {"vehicle": _vehicle_label, "location": _location_label, "zip": lambda v: f"ZIP {v}"}


def build_graph(df: pd.DataFrame) -> nx.Graph:
    """Policies on one side, the shared entities (vehicle, location, ZIP) on the other."""
    g = nx.Graph()
    for row in df.itertuples(index=False):
        pid = f"p:{row.policy_id}"
        g.add_node(pid, kind="policy", label=f"Claim #{row.policy_id}", fraud=int(row.fraud_reported),
                   state=row.policy_state, severity=row.incident_severity, amount=float(row.total_claim_amount))
        for kind, col in ENTITY_TYPES.items():
            value = getattr(row, col)
            eid = f"{kind[0]}:{value}"
            if eid not in g:
                g.add_node(eid, kind=kind, label=LABELS[kind](str(value)))
            g.add_edge(pid, eid)
    return g


def binomial_tail(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p): the chance of seeing at least k frauds by luck alone."""
    return min(1.0, sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def benjamini_hochberg(pvalues: list[float]) -> list[float]:
    """Adjust p-values so that the expected share of false leads among those flagged is controlled."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * m, 1.0
    for rank, i in reversed(list(enumerate(order, 1))):
        running = min(running, pvalues[i] * m / rank)
        adjusted[i] = running
    return adjusted


def investigation_leads(df: pd.DataFrame, limit: int = 15) -> dict:
    base = float(df["fraud_reported"].mean())
    rows = []
    for kind, col in ENTITY_TYPES.items():
        for value, grp in df.groupby(col):
            n = len(grp)
            if n >= MIN_CLAIMS_FOR_LEAD:
                k = int(grp["fraud_reported"].sum())
                rows.append({"kind": kind, "id": f"{kind[0]}:{value}", "label": LABELS[kind](str(value)), "claims": n, "frauds": k,
                             "rate": round(k / n, 3), "lift": round(k / n / base, 2), "p": binomial_tail(k, n, base)})
    for row, q in zip(rows, benjamini_hochberg([r["p"] for r in rows])):
        row["q"] = q
        row["significant"] = q < FDR_LEVEL
    rows.sort(key=lambda r: r["p"])
    tested = {kind: sum(1 for r in rows if r["kind"] == kind) for kind in ENTITY_TYPES}
    for r in rows:
        r["p"], r["q"] = round(r["p"], 4), round(r["q"], 4)
    return {"base_rate": round(base, 4), "min_claims": MIN_CLAIMS_FOR_LEAD, "fdr_level": FDR_LEVEL, "entities_tested": tested,
            "significant": sum(r["significant"] for r in rows), "leads": rows[:limit]}


def export_graph(g: nx.Graph, seed: int = 42, iterations: int = 120) -> dict:
    pos = nx.spring_layout(g, seed=seed, iterations=iterations, k=0.08)
    xs, ys = [p[0] for p in pos.values()], [p[1] for p in pos.values()]
    x0, y0, span = min(xs), min(ys), max(max(xs) - min(xs), max(ys) - min(ys)) or 1
    ids = list(g.nodes)
    index = {n: i for i, n in enumerate(ids)}
    nodes = []
    for n in ids:
        a = g.nodes[n]
        item = {"id": n, "k": a["kind"][0], "l": a["label"], "x": round((pos[n][0] - x0) / span * 1000, 1),
                "y": round((pos[n][1] - y0) / span * 1000, 1), "d": g.degree(n)}
        if a["kind"] == "policy":
            item.update(f=a["fraud"], s=a["state"], v=a["severity"], a=round(a["amount"]))
        nodes.append(item)
    return {"nodes": nodes, "edges": [[index[u], index[v]] for u, v in g.edges],
            "counts": {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(), "fraud_claims": sum(1 for n in nodes if n.get("f"))}}


def build(out_dir: Path = OUT_DIR, data_path: Path = DATA_PATH, iterations: int = 120) -> dict:
    df = pd.read_csv(data_path)
    graph = export_graph(build_graph(df), iterations=iterations)
    leads = investigation_leads(df)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "graph.json").write_text(json.dumps(graph, separators=(",", ":")), encoding="utf-8")
    (out_dir / "leads.json").write_text(json.dumps(leads, indent=1), encoding="utf-8")
    return {"graph": graph["counts"], "leads": leads["significant"]}


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_DIR
    print(build(out))
