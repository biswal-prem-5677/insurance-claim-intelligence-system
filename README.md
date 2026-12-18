<p align="center"><img src="assets/banner.svg" alt="Claim Intelligence" width="100%"></p>

# Claim Intelligence

Fraud-risk triage for motor insurance claims. Enter what you know at first notice of loss and get a fraud probability, a clear referral recommendation, and the inputs that moved the score. A second view shows how claims connect through the vehicles, locations and ZIP codes they share.

**[Try the live demo](https://biswal-prem-5677.github.io/insurance-claim-intelligence/)**. The real model runs in your browser, so nothing you type leaves your device.

## What you get

| | |
|---|---|
| **Score a claim** | 18 intake fields in, a probability, a band (*refer for review* or *routine handling*) and the top drivers out. Every field is required, and nothing is guessed. |
| **Investigate** | A fast, offline claim network (2,608 nodes, 3,000 links) with search, filters and a statistically tested list of **investigation leads**. |
| **Model card** | Bands, review capacity, calibration and ablations, generated from the training run. No hand-typed numbers. |

## How good is it? (the honest version)

Every claim is scored by models that never saw it (3 x 5-fold out-of-fold).

- **ROC-AUC 0.76** (95% CI 0.72 to 0.80), PR-AUC 0.48. Brier 0.139 against 0.186 for always guessing the base rate.
- Claims in the **HIGH band are 60% fraud**, claims in the **LOW band 11%** (base rate 25%).
- Reviewing the top **20%** of claims by score catches **47%** of the fraud (2.35x better than random).
- Probabilities are well calibrated where the claims are (predicted 13% / observed 11% for the low cluster, 55% / 60% for the high one).

Two findings worth knowing before you rely on it, both explained in [MODEL_CARD.md](MODEL_CARD.md):

1. **Damage severity carries almost all the signal.** A model with that single field scores 0.75 ROC-AUC; without it the model is barely better than chance (0.59).
2. **A hobbies column would raise AUC to 0.86 and is deliberately not used.** Two hobbies are labelled fraud far more often than any other, which is almost certainly an artifact of how the dataset was built, and profiling people by lifestyle is not a defensible fraud indicator. Age and sex are excluded too (they add nothing).

With 1,000 claims, treat this as a worked example of the method. Retrain and audit it on your own data before real use.

## Run it

```bash
git clone https://github.com/biswal-prem-5677/insurance-claim-intelligence-system.git
cd insurance-claim-intelligence-system
pip install -r requirements.txt               # Flask + gunicorn only
python -m claim_intel.web                     # http://127.0.0.1:5000
```

Production: `gunicorn --workers 2 --bind 0.0.0.0:8000 wsgi:app`. Health check: `GET /healthz`. The server is stateless, stores nothing, and never logs claim contents.

The investigation graph is built once on first visit (about 30 seconds). To prebuild it, or to retrain and rebuild everything:

```bash
pip install -r requirements-build.txt         # pandas, scikit-learn, xgboost, networkx (pinned)
python -m claim_intel.training                # models/model.json + models/metrics.json
python -m claim_intel.graph                   # build/graph.json + build/leads.json
python -m claim_intel.model_card              # MODEL_CARD.md
python -m claim_intel.build_demo              # docs/ (the static demo)
```

## API

```bash
curl -s -X POST http://127.0.0.1:5000/api/score -H "Content-Type: application/json" -d '{
  "policy_state":"IL","months_as_customer":60,"policy_annual_premium":1480,"policy_deductable":2000,
  "incident_type":"Multi-Vehicle Collision","collision_type":"Front Collision","incident_severity":"Major Damage",
  "incident_hour_of_the_day":2,"number_of_vehicles_involved":3,"property_damage":"?","police_report_available":"?",
  "bodily_injuries":2,"witnesses":0,"injury_claim":15000,"property_claim":14000,"vehicle_claim":52000,
  "auto_make":"Bmw","auto_year":2012}'
```

```json
{"probability": 0.5449, "band": "HIGH", "base_rate": 0.247,
 "drivers": [{"fields": ["incident_severity"], "label": "Damage severity", "value": "Major", "delta": 0.4212}, "..."],
 "warnings": [], "model_version": "2.0.0+..."}
```

`GET /api/schema` lists the fields and choices, `GET /api/examples` returns sample claims, `GET /api/model` returns the model card data. Invalid input returns **HTTP 422** with a message per field. Oversized or non-JSON bodies return 413 or 422.

## How it works

- **One schema** ([`claim_intel/schema.py`](claim_intel/schema.py)) drives the form, validation, API, model features and demo, so they cannot disagree.
- **The model is a JSON file.** XGBoost trains offline and exports its trees to `models/model.json`. Serving evaluates them in about 40 lines of pure Python (and the demo in JavaScript), so production needs no ML libraries and no pickles, which are unsafe to load.
- **The browser demo is the real model.** Tests run 319 claims (valid, edge-case and invalid) through both the Python and JavaScript scorers and require identical probabilities, bands, drivers, warnings and validation errors.
- **Explanations are reproducible.** Each driver is the change in score when that input is replaced by a typical value (occlusion), computed with the same code as the score.
- **Investigation leads are statistical, not decorative.** Entities with at least 5 claims are tested against the base rate (exact binomial) with Benjamini-Hochberg correction. On this data **nothing stands out** (the best candidate, one location at 44% fraud over 39 claims, does not survive correction), and the page says so.
- **Hardened by default.** Strict Content-Security-Policy, no inline scripts, no debug server, input size limits, no claim data in logs, API responses never cached.

## Project layout

```text
claim_intel/        schema, scoring, training, graph, model_card, build_demo, web (Flask), static/ and templates/
models/             model.json (served) and metrics.json (every reported number)
data/               claims.csv (working data) and raw/ (original Excel source)
docs/               the static demo, built by claim_intel.build_demo and served by GitHub Pages
tests/              schema, scoring, model integrity, API, graph statistics, demo sync, JS parity
MODEL_CARD.md       generated from models/metrics.json
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

They cover validation of every field, scoring invariants (for example Major Damage always outscores other severities), consistency between `model.json` and the data it was trained on, XGBoost-versus-pure-Python agreement on all 1,000 claims, the API and its security headers, the graph and the statistics (including a planted hotspot that must be detected), that `docs/` and `MODEL_CARD.md` are in sync with their sources, and Node-based parity between the Python and browser scorers (skipped if Node is absent).

## Publishing the demo

The live demo is served from the portfolio hub, [`biswal-prem-5677.github.io`](https://github.com/biswal-prem-5677/biswal-prem-5677.github.io), which holds a copy of `docs/` in its `insurance-claim-intelligence/` folder. To update it: rebuild with `python -m claim_intel.build_demo`, then copy `docs/` over that folder.

To serve it from this repository instead, use **Settings > Pages > Deploy from a branch > `main` / `/docs`**.

## What changed from v1

The first version served a model through 381 lines of rules that guessed 30 columns the form never collected, then multiplied the probability by hand-written factors (including an age adjustment). It also appended raw dollar amounts into a standardised dataset, ran Flask with the debug server on, and carried about 1,000 lines of unused code. v2 replaces all of that: the model sees only what the user enters, hand-tuned adjustments and protected attributes are gone, and the reported metrics are the real ones (the old README's F1 0.73 belonged to a model that could not be deployed).

---

Built by [Priyabrata Biswal](https://github.com/biswal-prem-5677) &middot; MIT license
