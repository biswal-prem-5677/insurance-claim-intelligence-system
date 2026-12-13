"""The claim-intake schema.

One definition drives everything: the web form, the JSON API, validation, the trained model
and the browser demo. Every field is something an adjuster knows at first notice of loss.
Protected attributes (age, sex) and identifiers (policy number, ZIP) are deliberately absent.
"""
from __future__ import annotations

UNKNOWN = "?"  # the dataset's own marker for "not known / not applicable"

_YNU = [["Yes", "Yes"], ["No", "No"], [UNKNOWN, "Unknown"]]

FIELDS: list[dict] = [
    # Policy
    {"key": "policy_state", "label": "State", "group": "Policy", "kind": "choice",
     "choices": [["OH", "Ohio"], ["IL", "Illinois"], ["IN", "Indiana"]]},
    {"key": "months_as_customer", "label": "Months as customer", "group": "Policy", "kind": "int", "min": 0, "max": 700},
    {"key": "policy_annual_premium", "label": "Annual premium (USD)", "group": "Policy", "kind": "float", "min": 100, "max": 20000},
    {"key": "policy_deductable", "label": "Deductible (USD)", "group": "Policy", "kind": "int", "min": 0, "max": 20000},
    # Incident
    {"key": "incident_type", "label": "Incident type", "group": "Incident", "kind": "choice",
     "choices": [["Multi-Vehicle Collision", "Multi-vehicle collision"], ["Single Vehicle Collision", "Single-vehicle collision"],
                 ["Vehicle Theft", "Vehicle theft"], ["Parked Car", "Parked car"]]},
    {"key": "collision_type", "label": "Collision type", "group": "Incident", "kind": "choice",
     "choices": [["Front Collision", "Front"], ["Rear Collision", "Rear"], ["Side Collision", "Side"], [UNKNOWN, "Not applicable / unknown"]]},
    {"key": "incident_severity", "label": "Damage severity", "group": "Incident", "kind": "choice",
     "choices": [["Trivial Damage", "Trivial"], ["Minor Damage", "Minor"], ["Major Damage", "Major"], ["Total Loss", "Total loss"]]},
    {"key": "incident_hour_of_the_day", "label": "Hour of day (0-23)", "group": "Incident", "kind": "int", "min": 0, "max": 23},
    {"key": "number_of_vehicles_involved", "label": "Vehicles involved", "group": "Incident", "kind": "int", "min": 1, "max": 20},
    {"key": "property_damage", "label": "Property damage", "group": "Incident", "kind": "choice", "choices": _YNU},
    {"key": "police_report_available", "label": "Police report", "group": "Incident", "kind": "choice", "choices": _YNU},
    {"key": "bodily_injuries", "label": "Bodily injuries", "group": "Incident", "kind": "int", "min": 0, "max": 20},
    {"key": "witnesses", "label": "Witnesses", "group": "Incident", "kind": "int", "min": 0, "max": 20},
    # Claim
    {"key": "injury_claim", "label": "Injury claim (USD)", "group": "Claim", "kind": "float", "min": 0, "max": 5_000_000},
    {"key": "property_claim", "label": "Property claim (USD)", "group": "Claim", "kind": "float", "min": 0, "max": 5_000_000},
    {"key": "vehicle_claim", "label": "Vehicle claim (USD)", "group": "Claim", "kind": "float", "min": 0, "max": 5_000_000},
    # Vehicle
    {"key": "auto_make", "label": "Vehicle make", "group": "Vehicle", "kind": "choice",
     "choices": [["Accura", "Acura"], ["Audi", "Audi"], ["Bmw", "BMW"], ["Chevrolet", "Chevrolet"], ["Dodge", "Dodge"], ["Ford", "Ford"],
                 ["Honda", "Honda"], ["Jeep", "Jeep"], ["Mercedes", "Mercedes"], ["Nissan", "Nissan"], ["Saab", "Saab"],
                 ["Suburu", "Subaru"], ["Toyota", "Toyota"], ["Volkswagen", "Volkswagen"]]},
    {"key": "auto_year", "label": "Vehicle model year", "group": "Vehicle", "kind": "int", "min": 1950, "max": 2035},
]

EXAMPLES: dict[str, dict] = {
    "Routine claim": {"policy_state": "OH", "months_as_customer": 190, "policy_annual_premium": 1250, "policy_deductable": 1000,
                      "incident_type": "Single Vehicle Collision", "collision_type": "Rear Collision", "incident_severity": "Minor Damage",
                      "incident_hour_of_the_day": 14, "number_of_vehicles_involved": 1, "property_damage": "No", "police_report_available": "Yes",
                      "bodily_injuries": 0, "witnesses": 2, "injury_claim": 0, "property_claim": 4200, "vehicle_claim": 9800,
                      "auto_make": "Toyota", "auto_year": 2008},
    "Major-damage claim": {"policy_state": "IL", "months_as_customer": 60, "policy_annual_premium": 1480, "policy_deductable": 2000,
                           "incident_type": "Multi-Vehicle Collision", "collision_type": "Front Collision", "incident_severity": "Major Damage",
                           "incident_hour_of_the_day": 2, "number_of_vehicles_involved": 3, "property_damage": UNKNOWN, "police_report_available": UNKNOWN,
                           "bodily_injuries": 2, "witnesses": 0, "injury_claim": 15000, "property_claim": 14000, "vehicle_claim": 52000,
                           "auto_make": "Bmw", "auto_year": 2012},
    "Total loss, theft": {"policy_state": "IN", "months_as_customer": 330, "policy_annual_premium": 980, "policy_deductable": 500,
                          "incident_type": "Vehicle Theft", "collision_type": UNKNOWN, "incident_severity": "Total Loss",
                          "incident_hour_of_the_day": 23, "number_of_vehicles_involved": 1, "property_damage": "No", "police_report_available": "Yes",
                          "bodily_injuries": 0, "witnesses": 1, "injury_claim": 0, "property_claim": 0, "vehicle_claim": 38000,
                          "auto_make": "Honda", "auto_year": 2005},
}

BY_KEY = {f["key"]: f for f in FIELDS}
CHOICE_VALUES = {f["key"]: [c[0] for c in f["choices"]] for f in FIELDS if f["kind"] == "choice"}
NUMERIC_KEYS = [f["key"] for f in FIELDS if f["kind"] != "choice"]
CATEGORICAL_KEYS = [f["key"] for f in FIELDS if f["kind"] == "choice"]
CLAIM_AMOUNT_KEYS = ["injury_claim", "property_claim", "vehicle_claim"]


class ValidationError(ValueError):
    """Raised with a ``{field: message}`` mapping when a claim is not valid."""

    def __init__(self, errors: dict[str, str]):
        super().__init__("; ".join(f"{k}: {v}" for k, v in errors.items()))
        self.errors = errors


def validate(raw: dict) -> dict:
    """Return a clean claim (numbers as numbers, choices checked) or raise ValidationError.

    Every field is required: nothing is guessed or defaulted, so the score always reflects
    exactly what the caller supplied.
    """
    if not isinstance(raw, dict):
        raise ValidationError({"_": "Expected a JSON object with the claim fields."})
    clean: dict = {}
    errors: dict[str, str] = {}
    for f in FIELDS:
        key, value = f["key"], raw.get(f["key"])
        if value is None or (isinstance(value, str) and not value.strip()):
            errors[key] = "This field is required."
            continue
        if f["kind"] == "choice":
            value = str(value).strip()
            if value not in CHOICE_VALUES[key]:
                errors[key] = "Choose one of: " + ", ".join(CHOICE_VALUES[key])
            else:
                clean[key] = value
            continue
        try:
            number = float(str(value).replace(",", "")) if isinstance(value, str) else float(value)
        except (TypeError, ValueError):
            errors[key] = "Enter a number."
            continue
        if number != number or number in (float("inf"), float("-inf")):
            errors[key] = "Enter a finite number."
        elif f["kind"] == "int" and number != int(number):
            errors[key] = "Enter a whole number."
        elif not f["min"] <= number <= f["max"]:
            errors[key] = f"Must be between {f['min']:g} and {f['max']:g}."
        else:
            clean[key] = int(number) if f["kind"] == "int" else number
    total = sum(clean.get(k, 0) for k in CLAIM_AMOUNT_KEYS)
    if not errors and total <= 0:
        errors["injury_claim"] = "The total claim amount must be greater than zero."
    if errors:
        raise ValidationError(errors)
    return clean
