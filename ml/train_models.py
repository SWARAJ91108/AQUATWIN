from pathlib import Path
import json
import joblib

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Optional XGBoost support (automatically compared if installed)
try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


# File locations
ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "aquatwin_wastewater_dataset.csv"
MODELS_DIR = ROOT / "ml" / "saved_models"
METRICS_PATH = ROOT / "ml" / "model_metrics.json"

# Water quality & process inputs (all known before/during treatment — no leakage)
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

# What we want to predict
TARGETS = [
    "Treated_BOD_mg_L",
    "Treated_COD_mg_L",
    "Treated_TSS_mg_L"
]

# Core 6 features for cleaner clustering separation
CLUSTER_FEATURES = [
    "pH", "COD_mg_L", "BOD_mg_L",
    "TSS_mg_L", "TDS_mg_L", "Ammonia_Nitrogen_mg_L"
]


# 1. Load dataset
def load_dataset():

    df = pd.read_csv(DATA_PATH)
    print("Total records:", len(df))

    df = df.drop_duplicates()
    print("Records after cleaning:", len(df))

    print("\nMissing values:")
    print(df[RAW_FEATURES + CATEGORICAL_FEATURES + TARGETS].isnull().sum())

    if not HAS_XGBOOST:
        print("\n[INFO] XGBoost is not installed yet (run: pip install xgboost). Comparing 3 sklearn models.")

    return df


# 2. Prepare data
def prepare_data():

    number_process = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])

    text_process = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numbers", number_process, RAW_FEATURES),
        ("text", text_process, CATEGORICAL_FEATURES)
    ])

    return preprocessor


def make_algorithms():
    """Always create fresh model objects per target so models NEVER overwrite each other."""
    algos = {
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "Extra Trees": ExtraTreesRegressor(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, random_state=42),
    }
    if HAS_XGBOOST:
        algos["XGBoost"] = XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            verbosity=0,
        )
    return algos


def extract_top_feature_importances(pipeline, top_n=8):
    """Return top_n human-readable feature importances from a fitted pipeline."""
    preprocessor = pipeline.named_steps["prepare"]
    regressor = pipeline.named_steps["model"]

    if not hasattr(regressor, "feature_importances_"):
        return []

    raw_names = preprocessor.get_feature_names_out()
    importances = regressor.feature_importances_

    # Group one-hot columns back to their parent feature name for easy reading
    grouped = {}
    for col_name, imp in zip(raw_names, importances):
        clean = col_name.replace("numbers__", "").replace("text__", "")
        # Collapse one-hot suffixes like "Treatment_Type_Activated Sludge Process"
        parent = clean
        for cat in CATEGORICAL_FEATURES:
            if clean.startswith(cat + "_"):
                parent = cat
                break
        grouped[parent] = grouped.get(parent, 0.0) + float(imp)

    total = sum(grouped.values()) or 1.0
    ranked = sorted(grouped.items(), key=lambda x: x[1], reverse=True)[:top_n]

    return [
        {"feature": name, "importance_pct": round((score / total) * 100.0, 1)}
        for name, score in ranked
    ]


# 3. Train and compare ML models
def train_models(df):

    features = RAW_FEATURES + CATEGORICAL_FEATURES
    models = {}
    results = {}

    for target in TARGETS:

        data = df.dropna(subset=[target])
        X = data[features]
        y = data[target]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        best_score = float("inf")
        best_model = None
        best_name = ""
        comparison = {}

        print("\nTarget:", target)

        # Fresh algorithm instances per target (prevents BOD/COD overwrite bug)
        for name, algorithm in make_algorithms().items():

            model = Pipeline([
                ("prepare", prepare_data()),
                ("model", algorithm)
            ])

            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

            mae = float(mean_absolute_error(y_test, predictions))
            rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
            r2 = float(r2_score(y_test, predictions))

            zero_count = int((predictions <= 0).sum())

            print(
                f"  {name:18s} -> MAE: {mae:6.2f} | RMSE: {rmse:6.2f} | R2: {r2:.4f}"
                + (f" | <=0 preds: {zero_count}" if zero_count > 0 else "")
            )

            comparison[name] = {
                "MAE": round(mae, 2),
                "RMSE": round(rmse, 2),
                "R2": round(r2, 4),
                "non_positive_preds": zero_count,
            }

            if rmse < best_score:
                best_score = rmse
                best_model = model
                best_name = name

        print("Best Model:", best_name)

        top_features = extract_top_feature_importances(best_model, top_n=8)
        models[target] = best_model
        results[target] = {
            "best_model": best_name,
            "MAE": comparison[best_name]["MAE"],
            "RMSE": comparison[best_name]["RMSE"],
            "R2": comparison[best_name]["R2"],
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "comparison": comparison,
            "feature_importance": top_features,
        }

    return models, results


# 4. Group similar water samples (K-Means on 6 core features for cleaner separation)
def train_clustering(df, n_clusters=4):

    X = df[CLUSTER_FEATURES]

    model = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("cluster", KMeans(n_clusters=n_clusters, random_state=42, n_init=10))
    ])

    labels = model.fit_predict(X)
    X_scaled = model[:-1].transform(X)
    score = silhouette_score(X_scaled, labels)

    print("\nK-Means Clustering (6 core features):")
    print("Groups:", n_clusters)
    print("Silhouette Score:", round(float(score), 4))

    return model, {
        "n_clusters": n_clusters,
        "features_used": CLUSTER_FEATURES,
        "silhouette_score": round(float(score), 4),
    }


# 5. Detect unusual readings (Isolation Forest)
def train_anomaly_detector(df):

    X = df[RAW_FEATURES]

    model = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("detector", IsolationForest(contamination=0.05, random_state=42))
    ])

    model.fit(X)
    preds = model.predict(X)
    flagged_count = int((preds == -1).sum())

    print("\nIsolation Forest Anomaly Detection:")
    print("Total samples checked:", len(preds))
    print("Flagged for review:", flagged_count)

    return model, {
        "total_checked": len(preds),
        "flagged_for_review": flagged_count,
    }


# 6. Save all trained models and full evaluation results
def save_outputs(models, results, kmeans_model, anomaly_model, extra_info):

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for name, model in models.items():
        filename = name.lower() + "_model.joblib"
        joblib.dump(model, MODELS_DIR / filename)

    joblib.dump(kmeans_model, MODELS_DIR / "kmeans_model.joblib")
    joblib.dump(anomaly_model, MODELS_DIR / "anomaly_model.joblib")

    summary = {
        "regression": results,
        "other_results": extra_info,
        "xgboost_compared": HAS_XGBOOST,
    }

    with open(METRICS_PATH, "w") as file:
        json.dump(summary, file, indent=2)

    print("\nAll models and detailed evaluation metrics saved successfully!")


def main():
    df = load_dataset()
    models, results = train_models(df)
    kmeans_model, kmeans_info = train_clustering(df)
    anomaly_model, anomaly_info = train_anomaly_detector(df)
    save_outputs(
        models,
        results,
        kmeans_model,
        anomaly_model,
        {
            "clustering": kmeans_info,
            "anomaly_detection": anomaly_info,
        },
    )


if __name__ == "__main__":
    main()
