"""Regenerate tests/fixtures/parity.json (the claims the Python and JavaScript scorers must agree on).

    python tests/make_parity_fixtures.py
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from claim_intel.schema import CHOICE_VALUES, EXAMPLES, FIELDS, ValidationError, validate  # noqa: E402
from claim_intel.scoring import load_model  # noqa: E402


def random_claim(rng: random.Random) -> dict:
    claim = {}
    for f in FIELDS:
        if f["kind"] == "choice":
            claim[f["key"]] = rng.choice(CHOICE_VALUES[f["key"]])
        else:
            lo, hi = f["min"], min(f["max"], {"policy_annual_premium": 4000, "months_as_customer": 600}.get(f["key"], f["max"]))
            if f["key"] in ("injury_claim", "property_claim", "vehicle_claim"):
                hi = 90000
            if f["key"] in ("number_of_vehicles_involved", "bodily_injuries", "witnesses"):
                hi = 6
            if f["key"] == "auto_year":
                lo, hi = 1990, 2018
            claim[f["key"]] = rng.randint(int(lo), int(hi)) if f["kind"] == "int" else round(rng.uniform(lo, hi), 2)
    return claim


def build_cases() -> list:
    rng = random.Random(7)
    df = pd.read_csv(ROOT / "data" / "claims.csv")
    cols = [f["key"] for f in FIELDS]
    claims = df[cols].sample(150, random_state=7).to_dict("records") + [random_claim(rng) for _ in range(150)] + list(EXAMPLES.values())
    base = dict(EXAMPLES["Routine claim"])
    invalid = [{}, [], None, {**base, "witnesses": -1}, {**base, "auto_make": "Tesla"}, {**base, "injury_claim": "abc"}, {**base, "bodily_injuries": 1.5},
               {**base, "injury_claim": 0, "property_claim": 0, "vehicle_claim": 0}, {**base, "policy_annual_premium": "  "}, {**base, "auto_year": 3000},
               {**base, "incident_hour_of_the_day": 24}, {k: v for k, v in base.items() if k != "policy_state"}, {**base, "vehicle_claim": "NaN"}]
    quirks = [{**base, "vehicle_claim": "12,500", "policy_state": " OH "}, {**base, "months_as_customer": "200.0"}, {**base, "auto_year": 1950, "vehicle_claim": 5_000_000}]
    model = load_model()
    cases = []
    for raw in claims + quirks + invalid:
        try:
            clean = validate(raw)
        except ValidationError as e:
            cases.append({"input": raw, "error": sorted(e.errors)})
            continue
        p = model.probability(clean)
        cases.append({"input": raw, "probability": round(p, 4), "band": model.band(p), "warnings": model.warnings(clean),
                      "drivers": {d["label"]: round(d["delta"], 4) for d in model.drivers(clean, p)}})
    return cases


def main() -> None:
    cases = build_cases()
    out = ROOT / "tests" / "fixtures" / "parity.json"
    out.write_text(json.dumps(cases), encoding="utf-8")
    print(f"{len(cases)} cases ({sum('error' in c for c in cases)} invalid) -> {out}")


if __name__ == "__main__":
    main()
