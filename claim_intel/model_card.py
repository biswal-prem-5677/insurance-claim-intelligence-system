"""Generate MODEL_CARD.md from models/metrics.json, so the document can never drift from the evidence.

    python -m claim_intel.model_card
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _pct(x: float, d: int = 0) -> str:
    return f"{x * 100:.{d}f}%"


def render(m: dict) -> str:
    bands = {b["band"]: b for b in m["band_table"]}
    abl = {a["variant"]: a for a in m["ablations"]}
    p = m["params"]
    rows = lambda items: "\n".join(items)
    band_rows = rows(f"| {b['band']} | {b['claims']} | {_pct(b['share'])} | {b['frauds']} | {_pct(b['fraud_rate'], 1)} |" for b in m["band_table"])
    cap_rows = rows(f"| top {_pct(r['review_share'])} ({r['claims_reviewed']} claims) | {_pct(r['recall'], 1)} | {_pct(r['precision'], 1)} | {r['lift']}x |" for r in m["review_capacity"])
    cal_rows = rows(f"| {r['range']} | {r['claims']} | {_pct(r['predicted'], 1)} | {_pct(r['observed'], 1)} |" for r in m["calibration"])
    abl_rows = rows(f"| {a['variant']} | {a['roc_auc']:.3f} | {a['pr_auc']:.3f} |" for a in m["ablations"])
    top = rows(f"| `{t['feature']}` | {t['gain']:.3f} |" for t in m["top_features"][:6])
    return f"""# Model card: claim fraud-risk score

*Generated from `models/metrics.json` by `python -m claim_intel.model_card`. Do not edit by hand.*

## Intended use

Prioritise insurance claims for **human review** at first notice of loss. The score says how much a claim resembles claims that turned out to be fraud, and which inputs drive that resemblance.

**Not intended for** denying, delaying or reducing a claim on the score alone, for scoring individuals rather than claims, or for any portfolio other than the one it was trained on without retraining and re-validation.

## Data

- {m['claims']:,} motor-insurance claims, {m['frauds']} labelled as fraud ({_pct(m['base_rate'], 1)}). File: `data/claims.csv` (SHA-256 prefix `{m['data_sha256']}`).
- Derived from `data/raw/Insurance Claim Prediction Dataset.xlsx` by adding four entity-ID columns (policy, vehicle, location, ZIP) and normalising some category spellings.
- The source of this dataset is a public benchmark-style table. Its fraud labels have patterns (see "What the model does not use") that suggest it is partly synthetic. Treat results as a worked example of the method.

## Inputs

Eighteen fields an adjuster knows at first notice of loss: policy (state, tenure, premium, deductible), incident (type, collision type, damage severity, hour, vehicles, property damage, police report, injuries, witnesses), claim amounts (injury, property, vehicle) and vehicle (make, model year). Every field is required: nothing is guessed or defaulted.

### What the model does not use, and why

- **Age and sex.** They add nothing ({abl['+ age and sex (excluded on purpose)']['roc_auc']:.3f} vs {abl['Final model (18 intake fields)']['roc_auc']:.3f} ROC-AUC) and have no place in a fraud decision.
- **Hobbies.** Adding them lifts ROC-AUC to **{abl['+ hobbies (excluded on purpose)']['roc_auc']:.3f}**, because two hobbies are labelled fraud far more often than the rest. That is almost certainly an artifact of how the dataset was built, and profiling people by lifestyle is not a defensible fraud indicator, so it is excluded despite the accuracy gain.
- **Identifiers and exact location** (policy number, ZIP code, address), education, occupation and relationship.

## Model

Gradient-boosted trees (XGBoost {m['versions']['xgboost']}): {p['n_estimators']} trees of depth {p['max_depth']}, learning rate {p['learning_rate']}, `min_child_weight` {p['min_child_weight']}, `reg_lambda` {p['reg_lambda']}, subsampling {p['subsample']}. Hyper-parameters were chosen by cross-validated log-loss on folds different from the ones reported below. The shipped model is fitted on all claims and exported to `models/model.json` (plain data, no pickles); the Python service and the browser demo both evaluate that file.

## Evaluation

Protocol: {m['protocol']}.

| Metric | Value |
|---|---|
| ROC-AUC | **{m['roc_auc']:.3f}** (95% bootstrap CI {m['roc_auc_95ci'][0]:.3f} to {m['roc_auc_95ci'][1]:.3f}) |
| PR-AUC | {m['pr_auc']:.3f} (base rate {m['base_rate']:.3f}) |
| Brier score | {m['brier']:.4f} (always predicting the base rate: {m['brier_baseline']:.4f}) |

### Risk bands

Scores fall into two clusters, so there are two bands, split at the base fraud rate ({m['bands']['high']:.2f}). A claim at or above it is referred for review.

| Band | Claims | Share | Frauds | Observed fraud rate |
|---|---|---|---|---|
{band_rows}

### Review capacity

If only part of the portfolio can be reviewed, highest scores first:

| Reviewed | Fraud caught (recall) | Precision | Lift over random |
|---|---|---|---|
{cap_rows}

### Calibration

| Score range | Claims | Mean predicted | Observed |
|---|---|---|---|
{cal_rows}

Ranges with very few claims are noisy and should not be over-read.

### What each input set contributes

Each row has its own hyper-parameter search.

| Input set | ROC-AUC | PR-AUC |
|---|---|---|
{abl_rows}

Most influential features (gain share):

| Feature | Gain |
|---|---|
{top}

## How scores are explained

For each input (claim amounts are grouped) the score is recomputed with that input replaced by a typical value (the training median or mode). The difference is that input's contribution in percentage points. It is an occlusion explanation: easy to read and exactly reproducible, but it describes this model's behaviour, not causes in the real world.

## Limitations

- **One dominant signal.** Damage severity carries almost all of the predictive power ({abl['Damage severity only']['roc_auc']:.3f} ROC-AUC alone vs {abl['Final model (18 intake fields)']['roc_auc']:.3f} for the full model; {abl['- damage severity']['roc_auc']:.3f} without it). Expect scores to be driven mostly by it.
- **Small sample.** {m['claims']:,} claims give wide error bars (see the interval above).
- **No fairness audit.** Protected attributes are excluded but proxies may remain. Audit before any production use.
- **Distribution shift.** Inputs outside the training range raise a warning in the product; the score is less reliable there.
- **Labels are outcomes of past processes**, which may themselves be biased.

## Reproduce

```bash
pip install -r requirements-build.txt
python -m claim_intel.training      # rewrites models/model.json and models/metrics.json
python -m claim_intel.model_card    # rewrites this file
python -m claim_intel.build_demo    # rewrites docs/
```
"""


def main() -> None:
    m = json.loads((ROOT / "models" / "metrics.json").read_text(encoding="utf-8"))
    (ROOT / "MODEL_CARD.md").write_text(render(m), encoding="utf-8")
    print("MODEL_CARD.md written")


if __name__ == "__main__":
    main()
