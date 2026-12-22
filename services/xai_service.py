"""Explainable AI (XAI) Service using SHAP for AquaTwin.

Explains individual predictions from the trained tree-based models
(Random Forest, Extra Trees, Gradient Boosting, XGBoost) by computing
per-feature SHAP contributions for a specific wastewater sample.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from services.ml_service import CATEGORICAL_FEATURES, RAW_FEATURES, TARGETS, load_models

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

_explainer_cache: Dict[str, Any] = {}


def _clean_feature_label(raw_name: str) -> str:
    clean = raw_name.replace("numbers__", "").replace("text__", "")
    for cat in CATEGORICAL_FEATURES:
        if clean.startswith(cat + "_"):
            return cat
    return clean


def _pretty_name(feature: str) -> str:
    mapping = {
        "BOD_mg_L": "Raw BOD (mg/L)",
        "COD_mg_L": "Raw COD (mg/L)",
        "TSS_mg_L": "Raw TSS (mg/L)",
        "TDS_mg_L": "Raw TDS (mg/L)",
        "pH": "pH",
        "Ammonia_Nitrogen_mg_L": "Ammonia Nitrogen (NH₃-N)",
        "Turbidity_NTU": "Turbidity (NTU)",
        "Dissolved_Oxygen_mg_L": "Dissolved Oxygen (DO)",
        "Temperature_C": "Temperature (°C)",
        "Electrical_Conductivity_uS_cm": "Electrical Conductivity",
        "Nitrate_mg_L": "Nitrate",
        "Phosphate_mg_L": "Phosphate",
        "Chloride_mg_L": "Chloride",
        "Sulphate_mg_L": "Sulphate",
        "Daily_Water_Volume_m3": "Daily Water Volume (m³)",
        "Treatment_Duration_Hours": "Treatment Duration (hrs)",
        "Chemical_Consumption_L": "Chemical Consumption (L)",
        "Wastewater_Source": "Wastewater Source",
        "Industry_Category": "Industry Category",
        "Treatment_Category": "Treatment Category",
        "Treatment_Type": "Treatment Type",
    }
    return mapping.get(feature, feature.replace("_", " "))


def _get_explainer(target: str, model_pipeline):
    if target not in _explainer_cache:
        regressor = model_pipeline.named_steps["model"]
        _explainer_cache[target] = shap.TreeExplainer(regressor)
    return _explainer_cache[target]


def explain_sample(input_data: Dict[str, Any], top_n: int = 6) -> Dict[str, Any]:
    """Compute SHAP feature contributions for BOD, COD, and TSS on a single sample."""
    if not HAS_SHAP:
        return {
            "available": False,
            "reason": "SHAP is not installed yet. Run: pip install shap matplotlib",
            "explanations": {},
        }

    models = load_models()
    row = {col: input_data.get(col) for col in RAW_FEATURES + CATEGORICAL_FEATURES}
    df = pd.DataFrame([row])

    explanations: Dict[str, Any] = {}

    for target in TARGETS:
        pipeline = models[target]
        preprocessor = pipeline.named_steps["prepare"]
        explainer = _get_explainer(target, pipeline)

        X_transformed = preprocessor.transform(df)
        if hasattr(X_transformed, "toarray"):
            X_transformed = X_transformed.toarray()

        shap_vals = explainer.shap_values(X_transformed)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        vals_1d = np.array(shap_vals).flatten()

        expected = explainer.expected_value
        if isinstance(expected, (list, np.ndarray)):
            base_val = round(float(np.array(expected).flatten()[0]), 2)
        else:
            base_val = round(float(expected), 2)

        raw_names = preprocessor.get_feature_names_out()

        # Group one-hot encoded categorical SHAP impacts back to parent feature
        grouped: Dict[str, float] = {}
        for col_name, s_val in zip(raw_names, vals_1d):
            parent = _clean_feature_label(str(col_name))
            grouped[parent] = grouped.get(parent, 0.0) + float(s_val)

        ranked = sorted(grouped.items(), key=lambda x: abs(x[1]), reverse=True)[:top_n]
        top_factors: List[Dict[str, Any]] = []

        for feat, contrib in ranked:
            rounded = round(contrib, 2)
            label = _pretty_name(feat)
            if rounded >= 0:
                direction = "increased"
                sentence = f"{label} increased the prediction by +{rounded} mg/L."
            else:
                direction = "decreased"
                sentence = f"{label} decreased the prediction by {rounded} mg/L."

            top_factors.append({
                "feature": label,
                "contribution": rounded,
                "direction": direction,
                "sentence": sentence,
            })

        explanations[target] = {
            "base_value": base_val,
            "top_factors": top_factors,
        }

    return {
        "available": True,
        "reason": None,
        "explanations": explanations,
    }


def save_shap_matplotlib_chart(explanation_entry: Dict[str, Any], target_label: str, output_path: str) -> None:
    """Optional helper to export a static Matplotlib SHAP bar chart PNG for reports."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    factors = explanation_entry.get("top_factors", [])
    if not factors:
        return

    labels = [f["feature"] for f in reversed(factors)]
    values = [f["contribution"] for f in reversed(factors)]
    colors = ["#dc2626" if v > 0 else "#0b6f70" for v in values]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(labels, values, color=colors)
    ax.axvline(0, color="#64748b", linewidth=0.9)
    ax.set_xlabel("SHAP Contribution (mg/L)")
    ax.set_title(f"Why {target_label} Was Predicted")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
