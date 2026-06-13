# evaluate_baseline.py

import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ---------------------------
# LOAD DATA
# ---------------------------

df = pd.read_csv("data/engineered_dataset.csv")

FEATURES = [
    "temperature_c",
    "rainfall_mm",
    "soil_moisture_pct",
    "river_level_m",
    "pressure_hpa",

    "rainfall_mm_lag1",
    # "soil_moisture_pct_lag1",
    "river_level_m_lag1",

    "rainfall_mm_mean_5",
    # "soil_moisture_pct_mean_5",
    "river_level_m_mean_5",

    # "hydro_index",
    # "vibration_energy",
    "signal_quality",
    "battery_voltage",
    "device_id_encoded"
]

df = df.dropna()

X = df[FEATURES]
y = df["label"]

# ---------------------------
# LOAD MODEL
# ---------------------------

model = joblib.load(
    "models/baseline_model.pkl"
)

# ---------------------------
# PREDICTIONS
# ---------------------------

preds = model.predict(X)

# ---------------------------
# METRICS
# ---------------------------

acc = accuracy_score(y, preds)

print("\nAccuracy:")
print(acc)

print("\nClassification Report:")
print(classification_report(y, preds))

print("\nConfusion Matrix:")
print(confusion_matrix(y, preds))

# ---------------------------
# TOP FEATURES
# ---------------------------

feature_importance = pd.read_csv(
    "outputs/feature_importance.csv"
)

print("\nTop 15 Features:\n")

print(
    feature_importance.head(15)
)