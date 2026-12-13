"""Score a claim with the exported model. Pure Python: no XGBoost or pickle needed at serving time.

The trained model is exported to ``models/model.json`` (trees plus everything needed to build the
feature vector). The browser demo evaluates the very same file, so both always agree.
"""
from __future__ import annotations

import json
import math
import struct
from functools import lru_cache
from pathlib import Path

from claim_intel.schema import BY_KEY, CATEGORICAL_KEYS, CHOICE_VALUES, CLAIM_AMOUNT_KEYS, NUMERIC_KEYS, validate

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.json"

NUMERIC_FEATURES = [
    "months_as_customer", "policy_annual_premium", "policy_deductable", "incident_hour_of_the_day",
    "number_of_vehicles_involved", "bodily_injuries", "witnesses", "injury_claim", "property_claim",
    "vehicle_claim", "auto_year",
]
DERIVED_FEATURES = ["total_claim", "claim_to_premium", "vehicle_share", "injury_share"]


def f32(x: float) -> float:
    """Round to 32-bit precision, because XGBoost compares features and thresholds as float32."""
    return struct.unpack("f", struct.pack("f", x))[0]


def feature_names() -> list[str]:
    onehot = [f"{k}={v}" for k in CATEGORICAL_KEYS for v in CHOICE_VALUES[k]]
    return NUMERIC_FEATURES + DERIVED_FEATURES + onehot


def build_vector(claim: dict) -> list[float]:
    """Turn a validated claim into the model's feature vector (the same code is used for training)."""
    total = sum(claim[k] for k in CLAIM_AMOUNT_KEYS)
    vec = [float(claim[k]) for k in NUMERIC_FEATURES]
    vec += [
        total,
        total / claim["policy_annual_premium"],
        claim["vehicle_claim"] / total if total else 0.0,
        claim["injury_claim"] / total if total else 0.0,
    ]
    vec += [1.0 if claim[k] == v else 0.0 for k in CATEGORICAL_KEYS for v in CHOICE_VALUES[k]]
    return vec


class Model:
    """Gradient-boosted trees evaluated exactly as XGBoost does (``x < threshold`` goes left)."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.trees = [
            {"left": t["left"], "right": t["right"], "feature": t["feature"], "value": [f32(v) for v in t["threshold"]]}
            for t in spec["trees"]
        ]
        self.base_margin = spec["base_margin"]
        self.baseline = spec["baseline"]
        self.bands = spec["bands"]
        self.train_range = spec["train_range"]
        if spec["features"] != feature_names():
            raise ValueError("model.json was trained with a different feature set than the code expects")

    def margin(self, vec: list[float]) -> float:
        x = [f32(v) for v in vec]
        total = self.base_margin
        for t in self.trees:
            node, left = 0, t["left"]
            while left[node] != -1:
                node = left[node] if x[t["feature"][node]] < t["value"][node] else t["right"][node]
            total += t["value"][node]  # a leaf stores its value in the same slot as a split threshold
        return total

    def probability(self, claim: dict) -> float:
        m = self.margin(build_vector(claim))
        return 1.0 / (1.0 + math.exp(-m))

    def band(self, p: float) -> str:
        return "HIGH" if p >= self.bands["high"] else "LOW"

    def drivers(self, claim: dict, p: float) -> list[dict]:
        """How much each input moves the score versus a typical claim (occlusion, in probability points)."""
        groups = [[k] for k in NUMERIC_KEYS + CATEGORICAL_KEYS if k not in CLAIM_AMOUNT_KEYS]
        groups.append(list(CLAIM_AMOUNT_KEYS))
        out = []
        for g in groups:
            probe = {**claim, **{k: self.baseline[k] for k in g}}
            delta = p - self.probability(probe)
            if len(g) > 1:
                label, shown = "Claim amounts", f"${sum(claim[k] for k in g):,.0f} total"
            else:
                f = BY_KEY[g[0]]
                label = f["label"].split(" (")[0]
                shown = dict(f["choices"]).get(claim[g[0]], claim[g[0]]) if f["kind"] == "choice" else f"{claim[g[0]]:g}"
            out.append({"fields": g, "label": label, "value": str(shown), "delta": delta})
        return sorted(out, key=lambda d: -abs(d["delta"]))

    def warnings(self, claim: dict) -> list[str]:
        notes = []
        for k, (lo, hi) in self.train_range.items():
            if not lo <= claim[k] <= hi:
                notes.append(f"{BY_KEY[k]['label'].split(' (')[0]} is outside the range the model was trained on ({lo:g} to {hi:g}); treat the score with extra caution.")
        return notes


@lru_cache(maxsize=1)
def load_model(path: str | None = None) -> Model:
    return Model(json.loads(Path(path or MODEL_PATH).read_text(encoding="utf-8")))


def score_claim(raw: dict, model: Model | None = None) -> dict:
    """Validate a claim and return its fraud probability, risk band, drivers and warnings."""
    model = model or load_model()
    claim = validate(raw)
    p = model.probability(claim)
    return {
        "probability": round(p, 4),
        "band": model.band(p),
        "base_rate": model.spec["base_rate"],
        "drivers": [{**d, "delta": round(d["delta"], 4)} for d in model.drivers(claim, p)],
        "warnings": model.warnings(claim),
        "model_version": model.spec["version"],
    }
