<p align="center"><img src="https://raw.githubusercontent.com/biswal-prem-5677/insurance-claim-intelligence-system/main/assets/banner.svg" alt="Insurance Claim Intelligence" width="100%"/></p>

# Insurance Claim Intelligence System

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
![Tests](https://img.shields.io/badge/tests-25%20passing-2ea44f)
![Flask](https://img.shields.io/badge/Flask-3.1-000000?logo=flask)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4-EC6B23)
![NetworkX](https://img.shields.io/badge/NetworkX-3.7-4B8BBE)
![License](https://img.shields.io/badge/License-MIT-green)

A fraud-investigation tool for motor-insurance claims. It combines an **explainable XGBoost risk model** with a **graph view of claims** (policies, vehicles, locations and ZIP codes) so that an investigator can score a new claim and then see how it connects to everything else.

## Key features

- **Claim risk scoring.** Eleven form fields in, a fraud probability, a risk level and plain-language reasons out.
- **Graph investigation dashboard.** 2,608 nodes and 3,000 edges, filterable by entity and graph metric, with formatted tooltips.
- **Add claims from the browser.** New claims are appended to both datasets in the correct units, and the graph can be regenerated from the UI.
- **Reproducible.** Training writes its own metrics file, dependencies are pinned, and 25 automated tests cover the model artifacts, data integrity, API and graph builder.

## Quick start

```bash
git clone https://github.com/biswal-prem-5677/insurance-claim-intelligence-system.git
cd insurance-claim-intelligence-system

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/fraud_investigation_system.py   # builds fraud_investigation_network.html (first run, ~15 s)
python run.py                              # opens http://127.0.0.1:5000
```

Run the tests:

```bash
pip install -r requirements-dev.txt
pytest
```

Retrain the model (rewrites `models/*_v2.pkl` and `models/metrics_v2.json`):

```bash
python src/train_model_v2.py
```

> `run.py` starts Flask **without** the debug server. Set `FLASK_DEBUG=1` only on your own machine, because the Werkzeug debugger allows remote code execution if it is reachable by others.

## The fraud model

The deployed model is **V2**: an XGBoost classifier on the **18 features that can be derived from the 11 form inputs**, so every score the app shows is computed from information the user actually entered. Results come from a stratified 80/20 split (800 train / 200 test, `random_state=42`).

| Metric (test set, n = 200) | Value |
|---|---|
| Accuracy | 0.825 |
| Precision | 0.617 |
| Recall | 0.755 |
| **F1** | **0.679** (95% bootstrap CI 0.568 – 0.769) |
| ROC-AUC | 0.794 |
| PR-AUC | 0.549 |
| Train F1 / gap | 0.714 / 0.035 |

Confusion matrix (rows = actual): legitimate 128 correct and 23 flagged in error; fraud 37 caught and 12 missed.

**Hyperparameters:** `learning_rate=0.05`, `max_depth=4`, `n_estimators=120`, `min_child_weight=8`, `subsample=0.7`, `colsample_bytree=0.7`, `reg_alpha=1.5`, `reg_lambda=2.0`, and `scale_pos_weight` set from the class ratio (about 3.04).

**V1 reference.** An earlier V1 model used 46 features and scored F1 0.730 (recall 85.7%, precision 63.6%, accuracy 84.5%). Several of those features cannot be derived from the web form, so V1 cannot serve the app, and V2 is the honest number to quote. The V1-vs-V2 comparison is printed by the training script.

<details>
<summary>Earlier model-selection study (V1 features)</summary>

| Model | F1 | Note |
|---|---|---|
| XGBoost (selected) | 0.7304 | best F1 and recall |
| Logistic Regression | 0.5821 | 20.8% lower F1 |
| Support Vector Machine | 0.5785 | 26.3% lower F1, slower inference |
| Random Forest | 0.5057 | 44.1% lower F1, misses too much fraud |

The code for this comparison is not part of this repository, so these figures are historical and cannot be reproduced from it.
</details>

### Limitations (please read)

- **Small test set.** With 200 test claims the F1 interval is wide (0.57 to 0.77). Treat the model as a triage aid, not an oracle.
- **Form-driven scores cluster.** The strongest signal in training is `incident_severity`, which the web form can only derive, so scores for typical inputs fall in a fairly narrow band (roughly 30 to 50%). Do not read small differences as meaningful.
- **No suspicious graph nodes on this data.** At the default `degree_centrality > 0.05` threshold the graph flags 0 nodes, so the dashboard currently reveals structure rather than fraud rings.
- **Data units.** `insurance_claims_graph_dataset.csv` holds real-world values (dollars, years). `insurance_claims_cleaned.csv` and `insurance_claims_feature_engineered.csv` hold standardised values, and the app converts new claims automatically.

---


## Using the System

### Web application

Run `python run.py` and open <http://127.0.0.1:5000>. The interface has three main sections:

#### **Home Page**
- Shows total claims in dataset
- Statistics about the graph
- Buttons to:
  - ➕ **Add New Claim** - Enter new insurance data
  - 📊 **View Dashboard** - Open fraud investigation dashboard
  - 🔄 **Regenerate Graph** - Update with new data

#### **Add New Claim**
- Fill in policy details:
  - Policy ID (auto-generated if empty)
  - Age, Gender, Region
  - Vehicle information (age, type, mileage)
  - Claim amount ($) and frequency
- Data is automatically appended to the dataset
- Saved to both `data/processed/insurance_claims_graph_dataset.csv` (real units) and `data/processed/insurance_claims_cleaned.csv` (standardised, converted automatically)

#### **Fraud Investigation Dashboard**
- Interactive PyVis network graph
- Left panel with filters and controls
- Real-time node filtering
- Physics simulation controls

---

## Dashboard Features

### Node Types (Color & Shape)

| Entity Type | Shape | Color | Represents |
|-----------|-------|-------|-----------|
| Policy Holder | Circle | Blue | People who filed claims |
| Vehicle | Triangle | Orange | Cars/Vehicles involved |
| Location | Square | Green | Geographic incident locations |
| ZIP Code | Diamond | Purple | Postal code regions |
| **Fraud Case** | Any | **Red border** | Connected to confirmed fraud |

### Filter Panel (Left Side)

#### **Checkbox Filters**
1. **Show Fraud Cases** - Only show nodes connected to fraud_reported = 1
2. **Shared Vehicles** - Vehicles used by multiple policyholders (fraud rings)
3. **Suspicious Nodes** - Nodes with high degree_centrality (network hubs)
   - Threshold: default 0.05 (5% importance)
4. **Frequent Accident Locations** - Locations with incident_count > N
5. **High Claim Connections** - Relationships with claims > $threshold

#### **Text Search Filters**
- **Search by Vehicle Name**: e.g., "SUV", "Sedan", "Two wheeler"
- **Search by Location**: e.g., "Downtown", "Airport", "Highway"
- **Search by ZIP Code**: e.g., "10001", "90210"

#### **Node Limit Slider**
- Show top 10-500 most important nodes (by degree centrality)
- Helps focus investigation on key actors

#### **Physics Controls**
- ❄️ **Freeze Layout** - Lock node positions
- ▶️ **Enable Physics** - Allow nodes to move/rearrange

#### **Action Buttons**
- **Apply Filters** - Apply all active filters
- **Reset** - Clear all filters, show full graph

---

## Understanding Node Information (Hover/Click)

When you hover over a node, a formatted tooltip appears with:

### Policy Holder Nodes 🧑
- Policy ID
- Name/Label
- Connections (relationships count)
- Network Importance (0-100%)
- Fraud Risk
- Shared Entities score

### Vehicle Nodes 🚗
- Vehicle ID
- Type (e.g., SUV, Sedan)
- Shared by N policies
- Risk Factor
- Frequency Score

### Location Nodes 📍
- Location ID
- Name
- Claims reported from location
- Incident Rate
- Frequency Score

### ZIP Code Nodes 📮
- ZIP Code
- Area Name
- Claims Activity count
- Concentration (%)
- Risk Level (0-10)

---

## Workflow Example

### Scenario: Investigate Suspected Fraud Ring

1. **Open Dashboard** (view_dashboard button)
2. **Enable Filters**:
   - ✅ Check "Shared Vehicles" - find cars used by multiple people
   - ✅ Check "Suspicious Nodes" - find central network hubs
   - Set Suspicious threshold to 0.10
3. **Apply Filters** - see filtered network
4. **Hover over Nodes** - read formatted info
5. **Examine Connections** - look for patterns:
   - Red edges = fraud claims
   - Thick edges = high-value claims
6. **Use Node Limit** - reduce to top 50 nodes for clarity

---

## Filter Logic Explanation

### What Gets Reduced When Filters Are Applied

| Filter | Node Reduction | Use Case |
|--------|---|---|
| **Show Fraud** | Only fraud-connected nodes remain | Focus on confirmed cases |
| **Shared Vehicles** | Only multi-use vehicles + their links | Find organized fraud rings |
| **Suspicious Nodes** | Only highly connected nodes | Identify fraud network hubs |
| **Frequent Locations** | Only high-incident locations | Find fraud hotspots |
| **High Claim Edges** | Only expensive relationships | Focus on high-value fraud |
| **Text Searches** | Only matching entity names | Find specific vehicles/locations/zips |

---

## Project structure

```text
insurance-claim-intelligence-system/
├── run.py                              # launcher (Flask, localhost, no debug server)
├── app/app.py                          # Flask app, API and claim entry
├── src/
│   ├── decision_engine.py              # form fields -> features -> risk score and reasons
│   ├── explainability.py               # feature attribution
│   ├── fraud_investigation_system.py   # NetworkX graph + PyVis dashboard
│   └── train_model_v2.py               # training, evaluation, metrics file
├── models/                             # fraud_model_v2.pkl, scaler_v2.pkl, feature_columns_v2.pkl, metrics_v2.json
├── data/
│   ├── Insurance Claim Prediction Dataset.xlsx
│   └── processed/                      # cleaned, feature-engineered and graph datasets
├── templates/                          # index.html, add_claim.html
├── tests/                              # 25 tests
├── docs/archive/                       # historical development notes
├── requirements.txt / requirements-dev.txt
└── pytest.ini
```

---


## Technical Details

### Graph Composition
- **Nodes**: 2,608
  - 1,000 Policy Holders
  - 564 Vehicles
  - 49 Locations
  - 995 ZIP Codes

- **Edges**: 3,000 (1,000 of each type)
  - Policy ↔ Vehicle
  - Policy ↔ Location
  - Policy ↔ ZIP code

### Fraud Detection Metrics
- **Degree Centrality**: Network importance (0-1)
- **Betweenness Centrality**: Bridge importance in network
- **Shared Entity Score**: Reuse frequency (vehicles/locations)
- **Fraud Flag**: Labels confirmed fraud cases (1 = fraud, 0 = normal)

### Data Pipeline
1. User adds claim in web app
2. Data saved to CSV
3. User clicks "Regenerate Graph"
4. Python runs `src/fraud_investigation_system.py`
5. Graph created with NetworkX
6. PyVis generates interactive visualization
7. Dashboard updates automatically

---

## Troubleshooting

### Dashboard Not Loading
- Regenerate graph: Click "🔄 Regenerate Graph"
- Check console (F12) for errors
- Ensure `fraud_investigation_network.html` exists

### Filters Not Working
- Click "Apply Filters" button
- Check browser console (F12) for JavaScript errors
- Reset filters if stuck

### New Claims Not Appearing
- Click "🔄 Regenerate Graph" after adding claims
- Regeneration takes 30-60 seconds

### Text Search Not Finding Results
- Ensure exact spelling/partial matches
- Search is case-insensitive
- Try shorter search terms

---

## API endpoints

```text
GET  /                      Home page
GET  /add_claim             Claim entry form
POST /api/predict_claim     Risk score for a claim (JSON)
POST /api/add_claim         Append a claim to both datasets (JSON)
POST /regenerate_graph      Rebuild the graph dashboard
GET  /view_graph            Fraud investigation dashboard (/view_dashboard redirects here)
GET  /api/stats             Dataset statistics (claim amounts in dollars)
```

Example:

```bash
curl -s -X POST http://127.0.0.1:5000/api/predict_claim -H "Content-Type: application/json" -d '{
  "age": 35, "gender": "M", "region": "OH", "vehicle_age": 5, "annual_mileage": 12000,
  "vehicle_type": "Toyota", "collision_type": "Rear Collision", "injury_severity": "Minor",
  "claim_amount": 8000, "claim_frequency": 1 }'
```

`fraud_probability` is returned as a **percentage (0 to 100)**. Invalid input returns HTTP 400 with `{"success": false, "error": "..."}`.

---

## Author

Built by **[Priyabrata Biswal](https://github.com/biswal-prem-5677)**. Released under the MIT license.

