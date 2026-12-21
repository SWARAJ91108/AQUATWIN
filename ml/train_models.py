from pathlib import Path
import json
import joblib

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# File locations
ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "aquatwin_wastewater_dataset.csv"
MODELS_DIR = ROOT / "ml" / "saved_models"
METRICS_PATH = ROOT / "ml" / "model_metrics.json"

# Water quality & process inputs (all known before/during treatment — no leakage)
RAW_FEATURES = [
    "pH", "COD_mg_L", "BOD_mg_L",
    "TSS_mg_L", "TDS_mg_L", "Ammonia_Nitrogen_mg_L",
    "Turbidity_NTU", "Dissolved_Oxygen_mg_L", "Temperature_C",
    "Electrical_Conductivity_uS_cm", "Nitrate_mg_L", "Phosphate_mg_L",
    "Chloride_mg_L", "Sulphate_mg_L",
    "Daily_Water_Volume_m3", "Treatment_Duration_Hours", "Chemical_Consumption_L",
]

# Treatment & source categories
CATEGORICAL_FEATURES = [
    "Wastewater_Source",
    "Industry_Category",
    "Treatment_Category",
    "Treatment_Type",
]

# What we want to predict
TARGETS = [
    "Treated_BOD_mg_L",
    "Treated_COD_mg_L",
    "Treated_TSS_mg_L"
]


# 1. Load dataset
def load_dataset():

    df = pd.read_csv(DATA_PATH)

    print("Total records:", len(df))

    # Remove duplicate rows
    df = df.drop_duplicates()

    print("Records after cleaning:", len(df))

    # Check missing values
    print("\nMissing values:")
    print(df[RAW_FEATURES + CATEGORICAL_FEATURES + TARGETS].isnull().sum())

    return df


# 2. Prepare data
def prepare_data():

    # Fill missing numbers with median
    number_process = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])

    # Fill missing text and convert text into numbers
    text_process = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine both processes
    preprocessor = ColumnTransformer([
        ("numbers", number_process, RAW_FEATURES),
        ("text", text_process, CATEGORICAL_FEATURES)
    ])

    return preprocessor


# 3. Train ML models
def train_models(df):

    features = RAW_FEATURES + CATEGORICAL_FEATURES

    models = {}
    results = {}

    for target in TARGETS:

        # Fresh algorithm instances per target so models never overwrite each other
        algorithms = {
            "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
            "Extra Trees": ExtraTreesRegressor(n_estimators=200, random_state=42),
            "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, random_state=42)
        }

        data = df.dropna(subset=[target])

        X = data[features]
        y = data[target]

        # Split data into training and testing
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        best_score = float("inf")
        best_model = None
        best_name = ""

        print("\nTarget:", target)

        # Train and compare all three algorithms
        for name, algorithm in algorithms.items():

            model = Pipeline([
                ("prepare", prepare_data()),
                ("model", algorithm)
            ])

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            # Calculate accuracy-related error scores
            mae = mean_absolute_error(y_test, predictions)
            rmse = np.sqrt(mean_squared_error(y_test, predictions))
            r2 = r2_score(y_test, predictions)

            print(name)
            print("MAE:", round(mae, 2))
            print("RMSE:", round(rmse, 2))
            print("R2 Score:", round(r2, 4))

            # Select model with lowest RMSE
            if rmse < best_score:
                best_score = rmse
                best_model = model
                best_name = name

        print("Best Model:", best_name)

        models[target] = best_model

        results[target] = {
            "best_model": best_name,
            "best_RMSE": round(best_score, 2)
        }

    return models, results

from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score


# 4. Group similar water samples (K-Means)
def train_clustering(df, n_clusters=4):

    X = df[RAW_FEATURES]

    model = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("cluster", KMeans(n_clusters=n_clusters, random_state=42, n_init=10))
    ])

    labels = model.fit_predict(X)

    # Measure how well-separated the groups are (-1 to 1; higher is better)
    X_scaled = model[:-1].transform(X)
    score = silhouette_score(X_scaled, labels)

    print("\nK-Means Clustering:")
    print("Groups:", n_clusters)
    print("Silhouette Score:", round(float(score), 4))

    return model, {"n_clusters": n_clusters, "silhouette_score": round(float(score), 4)}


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

    return model, {"total_checked": len(preds), "flagged_for_review": flagged_count}

# 6. Save all trained models and results
def save_outputs(models, results, kmeans_model, anomaly_model, extra_info):

    # Create folder if it doesn't exist
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Save three Random Forest models
    for name, model in models.items():

        filename = name.lower() + "_model.joblib"

        joblib.dump(model, MODELS_DIR / filename)

    # Save K-Means model
    joblib.dump(
        kmeans_model,
        MODELS_DIR / "kmeans_model.joblib"
    )

    # Save Isolation Forest model
    joblib.dump(
        anomaly_model,
        MODELS_DIR / "anomaly_model.joblib"
    )

    # Save evaluation results
    summary = {
        "regression": results,
        "other_results": extra_info
    }

    with open(METRICS_PATH, "w") as file:
        json.dump(summary, file, indent=2)

    print("All models saved successfully!")


# Main function
def main():

    # Load dataset
    df = load_dataset()

    # Train regression models
    models, results = train_models(df)

    # Train clustering model
    kmeans_model, kmeans_info = train_clustering(df)

    # Train anomaly detection model
    anomaly_model, anomaly_info = train_anomaly_detector(df)

    # Save everything
    save_outputs(
        models,
        results,
        kmeans_model,
        anomaly_model,
        {
            "clustering": kmeans_info,
            "anomaly_detection": anomaly_info
        }
    )


# Start program
if __name__ == "__main__":
    main()
