# Model card: claim fraud-risk score

*Generated from `models/metrics.json` by `python -m claim_intel.model_card`. Do not edit by hand.*

## Intended use

Prioritise insurance claims for **human review** at first notice of loss. The score says how much a claim resembles claims that turned out to be fraud, and which inputs drive that resemblance.

**Not intended for** denying, delaying or reducing a claim on the score alone, for scoring individuals rather than claims, or for any portfolio other than the one it was trained on without retraining and re-validation.

## Data

- 1,000 motor-insurance claims, 247 labelled as fraud (24.7%). File: `data/claims.csv` (SHA-256 prefix `3cc20e1659bab914`).
- Derived from `data/raw/Insurance Claim Prediction Dataset.xlsx` by adding four entity-ID columns (policy, vehicle, location, ZIP) and normalising some category spellings.
- The source of this dataset is a public benchmark-style table. Its fraud labels have patterns (see "What the model does not use") that suggest it is partly synthetic. Treat results as a worked example of the method.

## Inputs

Eighteen fields an adjuster knows at first notice of loss: policy (state, tenure, premium, deductible), incident (type, collision type, damage severity, hour, vehicles, property damage, police report, injuries, witnesses), claim amounts (injury, property, vehicle) and vehicle (make, model year). Every field is required: nothing is guessed or defaulted.

### What the model does not use, and why

- **Age and sex.** They add nothing (0.763 vs 0.763 ROC-AUC) and have no place in a fraud decision.
- **Hobbies.** Adding them lifts ROC-AUC to **0.858**, because two hobbies are labelled fraud far more often than the rest. That is almost certainly an artifact of how the dataset was built, and profiling people by lifestyle is not a defensible fraud indicator, so it is excluded despite the accuracy gain.
- **Identifiers and exact location** (policy number, ZIP code, address), education, occupation and relationship.

## Model

Gradient-boosted trees (XGBoost 3.4.1): 60 trees of depth 1, learning rate 0.05, `min_child_weight` 15, `reg_lambda` 2.0, subsampling 0.8. Hyper-parameters were chosen by cross-validated log-loss on folds different from the ones reported below. The shipped model is fitted on all claims and exported to `models/model.json` (plain data, no pickles); the Python service and the browser demo both evaluate that file.

## Evaluation

Protocol: 3 x 5-fold stratified out-of-fold predictions (averaged); every claim is scored by models that never saw it.

| Metric | Value |
|---|---|
| ROC-AUC | **0.763** (95% bootstrap CI 0.725 to 0.799) |
| PR-AUC | 0.481 (base rate 0.247) |
| Brier score | 0.1393 (always predicting the base rate: 0.1860) |

### Risk bands

Scores fall into two clusters, so there are two bands, split at the base fraud rate (0.25). A claim at or above it is referred for review.

| Band | Claims | Share | Frauds | Observed fraud rate |
|---|---|---|---|---|
| LOW | 724 | 72% | 80 | 11.0% |
| HIGH | 276 | 28% | 167 | 60.5% |

### Review capacity

If only part of the portfolio can be reviewed, highest scores first:

| Reviewed | Fraud caught (recall) | Precision | Lift over random |
|---|---|---|---|
| top 5% (50 claims) | 8.9% | 44.0% | 1.78x |
| top 10% (100 claims) | 21.9% | 54.0% | 2.19x |
| top 20% (200 claims) | 47.0% | 58.0% | 2.35x |
| top 30% (300 claims) | 68.4% | 56.3% | 2.28x |

### Calibration

| Score range | Claims | Mean predicted | Observed |
|---|---|---|---|
| 0.00-0.10 | 6 | 9.7% | 16.7% |
| 0.10-0.20 | 718 | 13.1% | 11.0% |
| 0.35-0.50 | 5 | 48.5% | 100.0% |
| 0.50-0.70 | 271 | 55.3% | 59.8% |

Ranges with very few claims are noisy and should not be over-read.

### What each input set contributes

Each row has its own hyper-parameter search.

| Input set | ROC-AUC | PR-AUC |
|---|---|---|
| Final model (18 intake fields) | 0.763 | 0.481 |
| + age and sex (excluded on purpose) | 0.763 | 0.478 |
| + hobbies (excluded on purpose) | 0.858 | 0.633 |
| - damage severity | 0.592 | 0.287 |
| Damage severity only | 0.753 | 0.481 |

Most influential features (gain share):

| Feature | Gain |
|---|---|
| `incident_severity=Major Damage` | 0.429 |
| `incident_severity=Minor Damage` | 0.172 |
| `vehicle_claim` | 0.091 |
| `claim_to_premium` | 0.071 |
| `property_claim` | 0.052 |
| `vehicle_share` | 0.044 |

## How scores are explained

For each input (claim amounts are grouped) the score is recomputed with that input replaced by a typical value (the training median or mode). The difference is that input's contribution in percentage points. It is an occlusion explanation: easy to read and exactly reproducible, but it describes this model's behaviour, not causes in the real world.

## Limitations

- **One dominant signal.** Damage severity carries almost all of the predictive power (0.753 ROC-AUC alone vs 0.763 for the full model; 0.592 without it). Expect scores to be driven mostly by it.
- **Small sample.** 1,000 claims give wide error bars (see the interval above).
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
