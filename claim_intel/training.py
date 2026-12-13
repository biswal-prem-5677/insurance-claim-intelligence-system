"""Reproducible training: ``python -m claim_intel.training``.

Writes ``models/model.json`` (trees, features, baseline, bands) and ``models/metrics.json``.
Every number in the README and the demo's model card comes from these two files.

Evaluation protocol: every claim is scored by models that never saw it (3 x 5-fold out-of-fold
predictions, averaged). Hyper-parameters are picked on different folds than the ones reported.
"""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from claim_intel import __version__
from claim_intel.schema import CATEGORICAL_KEYS, CHOICE_VALUES, EXAMPLES, FIELDS, NUMERIC_KEYS
from claim_intel.scoring import build_vector, feature_names

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "claims.csv"
MODEL_PATH = ROOT / "models" / "model.json"
METRICS_PATH = ROOT / "models" / "metrics.json"

TARGET = "fraud_reported"
SEED = 42
GRID = [{"max_depth": d, "n_estimators": n, "min_child_weight": w, "reg_lambda": lam}
        for d in (1, 2, 3) for n in (30, 60, 100, 200) for w in (1, 5, 15) for lam in (2.0, 10.0)]
FIXED = dict(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, n_jobs=1, tree_method="hist",
             random_state=SEED, verbosity=0, eval_metric="logloss")
# Scores are close to bimodal (see MODEL_CARD.md), so there are two bands, split at the dataset's
# base fraud rate: a claim scored above the average fraud rate is referred for review.


def load_claims() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    df = pd.read_csv(DATA_PATH)
    for f in FIELDS:
        col = df[f["key"]]
        if f["kind"] == "choice":
            unexpected = set(col.astype(str)) - set(CHOICE_VALUES[f["key"]])
            if unexpected:
                raise ValueError(f"{f['key']}: values not in schema: {sorted(unexpected)}")
        elif not col.between(f["min"], f["max"]).all():
            raise ValueError(f"{f['key']}: values outside the schema range")
    claims = df[[f["key"] for f in FIELDS]].to_dict("records")
    X = np.array([build_vector(c) for c in claims], dtype=np.float32)
    return df, X, df[TARGET].to_numpy()


def fit(X, y, params) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(**FIXED, **params).fit(X, y)


def oof_predictions(X, y, params, seeds) -> np.ndarray:
    out = np.zeros((len(seeds), len(y)))
    for r, seed in enumerate(seeds):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            out[r, te] = fit(X[tr], y[tr], params).predict_proba(X[te])[:, 1]
    return out.mean(axis=0)


def select_params(X, y) -> dict:
    scores = []
    for params in GRID:
        p = oof_predictions(X, y, params, seeds=[7])
        scores.append((log_loss(y, p), params))
    return min(scores, key=lambda s: s[0])[1]


def auc_ci(y, p, n_boot=2000) -> list[float]:
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y):
            vals.append(roc_auc_score(y[i], p[i]))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def choose_bands(y) -> dict:
    return {"high": round(float(y.mean()), 2)}


def band_table(y, p, bands) -> list[dict]:
    rows = []
    for name, mask in (("LOW", p < bands["high"]), ("HIGH", p >= bands["high"])):
        rows.append({"band": name, "claims": int(mask.sum()), "share": round(float(mask.mean()), 3),
                     "fraud_rate": round(float(y[mask].mean()), 3), "frauds": int(y[mask].sum())})
    return rows


def review_capacity(y, p) -> list[dict]:
    order = np.argsort(-p)
    rows = []
    for share in (0.05, 0.10, 0.20, 0.30):
        k = int(round(share * len(y)))
        caught = int(y[order[:k]].sum())
        rows.append({"review_share": share, "claims_reviewed": k, "precision": round(caught / k, 3),
                     "recall": round(caught / int(y.sum()), 3), "lift": round((caught / k) / float(y.mean()), 2)})
    return rows


def calibration(y, p) -> list[dict]:
    edges = [0, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0001]
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            rows.append({"range": f"{lo:.2f}-{min(hi, 1):.2f}", "claims": int(m.sum()), "predicted": round(float(p[m].mean()), 3), "observed": round(float(y[m].mean()), 3)})
    return rows


def ablations(df, X, y, params, names) -> list[dict]:
    """Each input set gets its own hyper-parameter search, so no variant is handicapped by the final model's settings."""
    seeds = [SEED, SEED + 1, SEED + 2]
    sev = [i for i, n in enumerate(names) if n.startswith("incident_severity=")]
    variants = {
        "Final model (18 intake fields)": X,
        "+ age and sex (excluded on purpose)": np.hstack([X, df[["age"]].to_numpy(dtype=np.float32), (df["insured_sex"] == "Male").to_numpy(dtype=np.float32)[:, None]]),
        "+ hobbies (excluded on purpose)": np.hstack([X, pd.get_dummies(df["insured_hobbies"]).to_numpy(dtype=np.float32)]),
        "- damage severity": np.delete(X, sev, axis=1),
        "Damage severity only": X[:, sev],
    }
    out = []
    for label, M in variants.items():
        p = oof_predictions(M, y, params if M is X else select_params(M, y), seeds)
        out.append({"variant": label, "roc_auc": round(float(roc_auc_score(y, p)), 4), "pr_auc": round(float(average_precision_score(y, p)), 4)})
    return out


def export_trees(model: xgb.XGBClassifier) -> tuple[list[dict], float]:
    raw = json.loads(model.get_booster().save_raw("json"))
    learner = raw["learner"]
    base = float(learner["learner_model_param"]["base_score"].strip("[]"))
    trees = []
    for t in learner["gradient_booster"]["model"]["trees"]:
        trees.append({"left": t["left_children"], "right": t["right_children"], "feature": t["split_indices"], "threshold": t["split_conditions"]})
    return trees, float(np.log(base / (1 - base)))


def main() -> None:
    df, X, y = load_claims()
    names = feature_names()
    print(f"{len(y)} claims, {int(y.sum())} fraud ({y.mean():.1%}), {X.shape[1]} features")

    params = select_params(X, y)
    print("selected:", params)
    seeds = [SEED, SEED + 1, SEED + 2]
    p = oof_predictions(X, y, params, seeds)
    bands = choose_bands(y)

    final = fit(X, y, params)
    trees, base_margin = export_trees(final)
    medians = df[NUMERIC_KEYS].median()
    baseline = {**{k: float(medians[k]) for k in NUMERIC_KEYS}, **{k: df[k].mode().iloc[0] for k in CATEGORICAL_KEYS}}
    train_range = {k: [float(df[k].min()), float(df[k].max())] for k in NUMERIC_KEYS}

    metrics = {
        "claims": int(len(y)), "frauds": int(y.sum()), "base_rate": round(float(y.mean()), 4),
        "protocol": "3 x 5-fold stratified out-of-fold predictions (averaged); every claim is scored by models that never saw it",
        "params": {**params, **{k: v for k, v in FIXED.items() if k in ("learning_rate", "subsample", "colsample_bytree")}},
        "roc_auc": round(float(roc_auc_score(y, p)), 4), "roc_auc_95ci": auc_ci(y, p),
        "pr_auc": round(float(average_precision_score(y, p)), 4), "brier": round(float(brier_score_loss(y, p)), 4),
        "brier_baseline": round(float(brier_score_loss(y, np.full(len(y), y.mean()))), 4),
        "bands": bands, "band_table": band_table(y, p, bands), "review_capacity": review_capacity(y, p),
        "calibration": calibration(y, p), "ablations": ablations(df, X, y, params, names),
        "top_features": sorted(({"feature": n, "gain": round(float(g), 4)} for n, g in zip(names, final.feature_importances_) if g > 0), key=lambda d: -d["gain"])[:12],
        "data_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()[:16],
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "xgboost": xgb.__version__},
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    spec = {
        "version": f"{__version__}+{metrics['data_sha256']}", "features": names, "base_margin": base_margin, "base_rate": metrics["base_rate"],
        "baseline": baseline, "train_range": train_range, "bands": bands, "trees": trees,
        "card": {k: metrics[k] for k in ("claims", "frauds", "roc_auc", "roc_auc_95ci", "pr_auc", "brier", "brier_baseline", "band_table", "review_capacity", "calibration", "ablations", "top_features", "protocol")},
        "schema": FIELDS, "examples": EXAMPLES,
    }
    MODEL_PATH.write_text(json.dumps(spec, separators=(",", ":")), encoding="utf-8")
    print(f"AUC {metrics['roc_auc']} {metrics['roc_auc_95ci']} | PR-AUC {metrics['pr_auc']} | Brier {metrics['brier']} (base {metrics['brier_baseline']}) | high band >= {bands['high']}")
    for r in metrics["band_table"]: print("  ", r)
    for r in metrics["review_capacity"]: print("  ", r)
    for r in metrics["ablations"]: print("  ", r)
    print(f"model.json: {MODEL_PATH.stat().st_size // 1024} KB, {len(trees)} trees")


if __name__ == "__main__":
    main()
