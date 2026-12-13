import json

from tests.conftest import ROOT

README = (ROOT / "README.md").read_text(encoding="utf-8")
M = json.loads((ROOT / "models" / "metrics.json").read_text())


def test_readme_numbers_match_the_metrics_file():
    bands = {b["band"]: b for b in M["band_table"]}
    cap20 = next(r for r in M["review_capacity"] if r["review_share"] == 0.2)
    abl = {a["variant"]: a["roc_auc"] for a in M["ablations"]}
    expected = [f"ROC-AUC {M['roc_auc']:.2f}", f"{M['roc_auc_95ci'][0]:.2f} to {M['roc_auc_95ci'][1]:.2f}", f"PR-AUC {M['pr_auc']:.2f}",
                f"Brier {M['brier']:.3f}", f"{M['brier_baseline']:.3f}", f"{bands['HIGH']['fraud_rate'] * 100:.0f}% fraud", f"LOW band {bands['LOW']['fraud_rate'] * 100:.0f}%",
                f"{cap20['recall'] * 100:.0f}%", f"{cap20['lift']}x",
                f"{abl['Damage severity only']:.2f} ROC-AUC", f"({abl['- damage severity']:.2f})", f"to {abl['+ hobbies (excluded on purpose)']:.2f}"]
    missing = [e for e in expected if e not in README]
    assert not missing, f"README quotes numbers that differ from models/metrics.json: {missing}"


def test_readme_example_response_matches_the_real_one():
    from claim_intel.scoring import score_claim
    claim = json.loads(README.split("-d '")[1].split("}'")[0] + "}")
    r = score_claim(claim)
    assert f'"probability": {r["probability"]}' in README and r["band"] == "HIGH"
    assert f'"delta": {r["drivers"][0]["delta"]}' in README
