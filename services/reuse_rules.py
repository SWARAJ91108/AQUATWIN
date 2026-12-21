# Illustrative non-potable reuse criteria (decision-support prototype only).
# Checked STRICTLY against measured post-treatment lab readings — never ML predictions.
# Always verify against your exact local/jurisdictional regulatory standard before real use.

CRITERIA_VERSION = "illustrative-non-potable-v2.0"

REUSE_APPLICATIONS = [
    {
        "key": "gardening",
        "name": "Gardening",
        "description": "Home, campus, and ornamental plant watering (non-potable).",
        "limits": {
            "pH": {"label": "pH", "unit": "pH", "min": 6.5, "max": 8.5, "rule": "6.5 – 8.5"},
            "BOD": {"label": "BOD", "unit": "mg/L", "min": 0, "max": 20, "rule": "≤ 20 mg/L"},
            "COD": {"label": "COD", "unit": "mg/L", "min": 0, "max": 100, "rule": "≤ 100 mg/L"},
            "TSS": {"label": "TSS", "unit": "mg/L", "min": 0, "max": 30, "rule": "≤ 30 mg/L"},
            "TDS": {"label": "TDS", "unit": "mg/L", "min": 0, "max": 2100, "rule": "≤ 2,100 mg/L"},
        },
    },
    {
        "key": "agricultural_irrigation",
        "name": "Agricultural Irrigation",
        "description": "Controlled non-potable crop/farm irrigation (verify pathogen & salt limits locally).",
        "limits": {
            "pH": {"label": "pH", "unit": "pH", "min": 6.0, "max": 8.5, "rule": "6.0 – 8.5"},
            "BOD": {"label": "BOD", "unit": "mg/L", "min": 0, "max": 30, "rule": "≤ 30 mg/L"},
            "COD": {"label": "COD", "unit": "mg/L", "min": 0, "max": 120, "rule": "≤ 120 mg/L"},
            "TSS": {"label": "TSS", "unit": "mg/L", "min": 0, "max": 35, "rule": "≤ 35 mg/L"},
            "TDS": {"label": "TDS", "unit": "mg/L", "min": 0, "max": 2000, "rule": "≤ 2,000 mg/L"},
        },
    },
    {
        "key": "industrial_cooling",
        "name": "Industrial Cooling",
        "description": "Makeup water for cooling towers and selected non-potable industrial processes.",
        "limits": {
            "pH": {"label": "pH", "unit": "pH", "min": 6.5, "max": 8.5, "rule": "6.5 – 8.5"},
            "BOD": {"label": "BOD", "unit": "mg/L", "min": 0, "max": 30, "rule": "≤ 30 mg/L"},
            "COD": {"label": "COD", "unit": "mg/L", "min": 0, "max": 100, "rule": "≤ 100 mg/L"},
            "TSS": {"label": "TSS", "unit": "mg/L", "min": 0, "max": 30, "rule": "≤ 30 mg/L"},
            "TDS": {"label": "TDS", "unit": "mg/L", "min": 0, "max": 1000, "rule": "≤ 1,000 mg/L"},
        },
    },
    {
        "key": "toilet_flushing",
        "name": "Toilet Flushing",
        "description": "Non-potable flushing water for buildings, campuses, and offices.",
        "limits": {
            "pH": {"label": "pH", "unit": "pH", "min": 6.5, "max": 8.5, "rule": "6.5 – 8.5"},
            "BOD": {"label": "BOD", "unit": "mg/L", "min": 0, "max": 10, "rule": "≤ 10 mg/L"},
            "COD": {"label": "COD", "unit": "mg/L", "min": 0, "max": 50, "rule": "≤ 50 mg/L"},
            "TSS": {"label": "TSS", "unit": "mg/L", "min": 0, "max": 10, "rule": "≤ 10 mg/L"},
            "NH3N": {"label": "NH₃-N", "unit": "mg/L", "min": 0, "max": 5, "rule": "≤ 5 mg/L"},
        },
    },
    {
        "key": "landscaping",
        "name": "Landscaping",
        "description": "Parks, lawns, roadside green belts, and large outdoor grounds (non-potable).",
        "limits": {
            "pH": {"label": "pH", "unit": "pH", "min": 6.5, "max": 8.5, "rule": "6.5 – 8.5"},
            "BOD": {"label": "BOD", "unit": "mg/L", "min": 0, "max": 20, "rule": "≤ 20 mg/L"},
            "COD": {"label": "COD", "unit": "mg/L", "min": 0, "max": 100, "rule": "≤ 100 mg/L"},
            "TSS": {"label": "TSS", "unit": "mg/L", "min": 0, "max": 30, "rule": "≤ 30 mg/L"},
            "TDS": {"label": "TDS", "unit": "mg/L", "min": 0, "max": 2100, "rule": "≤ 2,100 mg/L"},
        },
    },
]


def evaluate_reuse(measured_values):
    """Check actual post-treatment lab measurements against all 5 non-potable reuse purposes."""
    assessments = []

    for app_spec in REUSE_APPLICATIONS:
        checks = []
        has_fail = False
        has_missing = False

        for param, lim in app_spec["limits"].items():
            val = measured_values.get(param)

            if val is None:
                has_missing = True
                checks.append({
                    "parameter": lim["label"],
                    "measured": None,
                    "unit": lim["unit"],
                    "rule": lim["rule"],
                    "status": "missing",
                })
            else:
                num = float(val)
                ok = lim["min"] <= num <= lim["max"]
                if not ok:
                    has_fail = True
                checks.append({
                    "parameter": lim["label"],
                    "measured": round(num, 2),
                    "unit": lim["unit"],
                    "rule": lim["rule"],
                    "status": "pass" if ok else "fail",
                })

        if has_fail:
            overall = "fails_criteria"
            overall_label = "Fail"
        elif has_missing:
            overall = "incomplete"
            overall_label = "Missing / Incomplete"
        else:
            overall = "meets_configured_criteria"
            overall_label = "Pass (Configured Criteria)"

        assessments.append({
            "key": app_spec["key"],
            "name": app_spec["name"],
            "description": app_spec["description"],
            "criteria_version": CRITERIA_VERSION,
            "status": overall,
            "status_label": overall_label,
            "checks": checks,
        })

    return assessments
