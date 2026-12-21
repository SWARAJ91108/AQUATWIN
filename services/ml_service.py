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

# Values to predict
TARGETS = [
    "Treated_BOD_mg_L",
    "Treated_COD_mg_L",
    "Treated_TSS_mg_L"
]


# 1. Load trained models
def load_models():

    models = {}

    for target in TARGETS:

        filename = target.lower() + "_model.joblib"

        models[target] = joblib.load(MODELS_DIR / filename)

    models["kmeans"] = joblib.load(MODELS_DIR / "kmeans_model.joblib")

    models["anomaly"] = joblib.load(MODELS_DIR / "anomaly_model.joblib")

    return models


# 2. Load model performance results
def load_metrics():

    if METRICS_PATH.exists():

        with open(METRICS_PATH, "r") as file:
            return json.load(file)

    return {}


# 3. Predict water quality
def predict_sample(input_data):

    models = load_models()

    # Convert user input into a DataFrame
    row = {}

    for col in RAW_FEATURES + CATEGORICAL_FEATURES:
        row[col] = input_data.get(col)

    df = pd.DataFrame([row])

    # Predict treated BOD, COD and TSS
    predictions = {}

    for target in TARGETS:

        value = models[target].predict(df)[0]

        predictions[target] = round(max(0, float(value)), 2)

    # Calculate pollution removal percentages
    removal = {}

    removal["BOD_Removal_Pct"] = round(
        (float(input_data["BOD_mg_L"]) - predictions["Treated_BOD_mg_L"])
        / float(input_data["BOD_mg_L"]) * 100, 1
    ) if float(input_data["BOD_mg_L"]) > 0 else 0

    removal["COD_Removal_Pct"] = round(
        (float(input_data["COD_mg_L"]) - predictions["Treated_COD_mg_L"])
        / float(input_data["COD_mg_L"]) * 100, 1
    ) if float(input_data["COD_mg_L"]) > 0 else 0

    removal["TSS_Removal_Pct"] = round(
        (float(input_data["TSS_mg_L"]) - predictions["Treated_TSS_mg_L"])
        / float(input_data["TSS_mg_L"]) * 100, 1
    ) if float(input_data["TSS_mg_L"]) > 0 else 0

    # Find wastewater group
    cluster = models["kmeans"].predict(df[RAW_FEATURES])[0]

    # Check for unusual readings
    anomaly = models["anomaly"].predict(df[RAW_FEATURES])[0]

    # Return all results
    return {
        "predictions": predictions,
        "removal_percentages": removal,
        "cluster_group": int(cluster),
        "is_anomaly": bool(anomaly == -1),
        "metrics": load_metrics()
    }
