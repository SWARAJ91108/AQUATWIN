from pathlib import Path
import json
import joblib
import pandas as pd

# File locations
ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = ROOT / "ml" / "saved_models"
METRICS_PATH = ROOT / "ml" / "model_metrics.json"


# Input columns
RAW_FEATURES = [
    "pH", "COD_mg_L", "BOD_mg_L",
    "TSS_mg_L", "TDS_mg_L", "Ammonia_Nitrogen_mg_L",
    "Turbidity_NTU", "Dissolved_Oxygen_mg_L",
    "Temperature_C", "Electrical_Conductivity_uS_cm",
    "Nitrate_mg_L", "Phosphate_mg_L",
    "Chloride_mg_L", "Sulphate_mg_L",
    "Daily_Water_Volume_m3", "Treatment_Duration_Hours",
    "Chemical_Consumption_L"
]

CATEGORICAL_FEATURES = [
    "Wastewater_Source",
    "Industry_Category",
    "Treatment_Category",
    "Treatment_Type"
]

CLUSTER_FEATURES = [
    "pH", "COD_mg_L", "BOD_mg_L",
    "TSS_mg_L", "TDS_mg_L", "Ammonia_Nitrogen_mg_L"
]

# Values to predict
TARGETS = [
    "Treated_BOD_mg_L",
    "Treated_COD_mg_L",
    "Treated_TSS_mg_L"
]

_cache = {}


# 1. Load trained models (cached in memory for fast requests)
def load_models():

    if "models" in _cache:
        return _cache["models"]

    models = {}

    for target in TARGETS:
        filename = target.lower() + "_model.joblib"
        models[target] = joblib.load(MODELS_DIR / filename)

    models["kmeans"] = joblib.load(MODELS_DIR / "kmeans_model.joblib")
    models["anomaly"] = joblib.load(MODELS_DIR / "anomaly_model.joblib")

    _cache["models"] = models
    return models


# 2. Load model performance results
def load_metrics():

    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r") as file:
            return json.load(file)

    return {}


def _confidence_info(raw_pred, target_metrics, is_anomaly):
    """Build an honest prediction range and confidence label from held-out R2 & RMSE."""
    rmse = target_metrics.get("RMSE")
    r2 = target_metrics.get("R2")

    # Detect near-zero or clamped negative prediction for reliability warning
    near_zero_warning = raw_pred <= 0.5

    if rmse is not None:
        low = round(max(0.0, raw_pred - rmse), 2)
        high = round(raw_pred + rmse, 2)
    else:
        low = None
        high = None

    if is_anomaly:
        label = "Low (Unusual Input)"
    elif near_zero_warning:
        label = "Low (Near-Zero Estimate)"
    elif r2 is not None and r2 >= 0.90:
        label = "High"
    elif r2 is not None and r2 >= 0.80:
        label = "Moderate"
    else:
        label = "Limited"

    return {
        "range_low": low,
        "range_high": high,
        "label": label,
        "near_zero_warning": near_zero_warning,
        "r2": r2,
        "rmse": rmse,
        "mae": target_metrics.get("MAE"),
        "best_model": target_metrics.get("best_model"),
    }


# 3. Predict water quality, confidence ranges, cluster group, and anomaly flag
def predict_sample(input_data):

    models = load_models()
    metrics = load_metrics()
    reg_metrics = metrics.get("regression", {})

    # Convert user input into a 1-row DataFrame
    row = {}
    for col in RAW_FEATURES + CATEGORICAL_FEATURES:
        row[col] = input_data.get(col)

    df = pd.DataFrame([row])

    # Check for unusual readings first (used for confidence adjustment)
    anomaly = models["anomaly"].predict(df[RAW_FEATURES])[0]
    is_anomaly = bool(anomaly == -1)

    # Predict treated BOD, COD and TSS + confidence intervals
    predictions = {}
    raw_predictions = {}
    confidence = {}

    for target in TARGETS:
        raw_val = float(models[target].predict(df)[0])
        raw_predictions[target] = round(raw_val, 2)
        clamped = round(max(0.0, raw_val), 2)
        predictions[target] = clamped
        confidence[target] = _confidence_info(
            clamped,
            reg_metrics.get(target, {}),
            is_anomaly,
        )

    # Calculate pollution removal percentages
    removal = {}
    for raw_col, pred_col, out_col in [
        ("BOD_mg_L", "Treated_BOD_mg_L", "BOD_Removal_Pct"),
        ("COD_mg_L", "Treated_COD_mg_L", "COD_Removal_Pct"),
        ("TSS_mg_L", "Treated_TSS_mg_L", "TSS_Removal_Pct"),
    ]:
        raw_val = input_data.get(raw_col)
        if raw_val and float(raw_val) > 0:
            pct = (float(raw_val) - predictions[pred_col]) / float(raw_val) * 100
            removal[out_col] = round(max(0.0, min(100.0, pct)), 1)
        else:
            removal[out_col] = 0

    # Find wastewater group (handles both 6-feature and legacy 17-feature kmeans safely)
    try:
        cluster = models["kmeans"].predict(df[CLUSTER_FEATURES])[0]
    except Exception:
        cluster = models["kmeans"].predict(df[RAW_FEATURES])[0]

    # Track how many optional features were actually provided
    provided_count = sum(1 for col in RAW_FEATURES if input_data.get(col) is not None)

    return {
        "predictions": predictions,
        "raw_predictions": raw_predictions,
        "confidence": confidence,
        "removal_percentages": removal,
        "cluster_group": int(cluster),
        "is_anomaly": is_anomaly,
        "provided_feature_count": provided_count,
        "total_numeric_features": len(RAW_FEATURES),
        "metrics": metrics,
    }
