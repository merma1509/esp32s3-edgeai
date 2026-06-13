import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# LOAD DATA

DATASET = "data/engineered_dataset.csv"

df = pd.read_csv(DATASET)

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

df = df.sort_values("timestamp")

split_idx = int(len(df) * 0.8)

train_df = df.iloc[:split_idx]
test_df = df.iloc[split_idx:]

X_train = train_df[FEATURES]
y_train = train_df["label"]

X_test = test_df[FEATURES]
y_test = test_df["label"]

print(f"Train samples: {len(X_train)}")
print(f"Test samples : {len(X_test)}")

# RANDOM FOREST BASELINE
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# QUICK VALIDATION
preds = model.predict(X_test)

print("\nClassification Report:\n")
print(classification_report(y_test, preds))

# SAVE MODEL
joblib.dump(model, "models/baseline_model.pkl")

print("\nModel saved:")
print("models/baseline_model.pkl")

# SAVE FEATURE IMPORTANCE
importance_df = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

importance_df.to_csv(
    "outputs/feature_importance.csv",
    index=False
)

print("\nFeature importance saved:")
print("outputs/feature_importance.csv")