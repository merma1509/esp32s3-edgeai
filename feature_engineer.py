import pandas as pd
import numpy as np

# Converts raw IoT telemetry into ML-ready features
class FeatureEngineer:

    def __init__(self, window_size=5):
        self.window_size = window_size

    # MAIN PIPELINE
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:

        df = df.copy()

        # Ensure correct ordering
        df = df.sort_values(["device_id", "timestamp"])

        # 1. LAG FEATURES (Temporal Memory)
        df = self._add_lag_features(df)

        # 2. ROLLING STATISTICS (Signal smoothing)
        df = self._add_rolling_features(df)

        # 3. PHYSICAL SYSTEM FEATURES
        df = self._add_physical_features(df)

        # 4. VIBRATION FEATURES
        df = self._add_vibration_features(df)

        # 5. IoT OPERATIONAL FEATURES
        df = self._add_iot_features(df)

        # 6. DEVICE ENCODING
        df = self._encode_devices(df)

        # CLEANING
        df = self._final_clean(df)

        return df

    # 1. LAG FEATURES
    def _add_lag_features(self, df):

        cols = ["rainfall_mm", "soil_moisture_pct", "river_level_m"]

        for col in cols:
            df[f"{col}_lag1"] = df.groupby("device_id")[col].shift(1)
            df[f"{col}_lag3"] = df.groupby("device_id")[col].shift(3)

        return df

    # 2. ROLLING FEATURES
    def _add_rolling_features(self, df):

        window = self.window_size
        cols = ["rainfall_mm", "soil_moisture_pct", "river_level_m"]

        for col in cols:
            grouped = df.groupby("device_id")[col]

            df[f"{col}_mean_{window}"] = grouped.transform(lambda x: x.rolling(window).mean())
            df[f"{col}_std_{window}"]  = grouped.transform(lambda x: x.rolling(window).std())
            df[f"{col}_max_{window}"]  = grouped.transform(lambda x: x.rolling(window).max())

        return df

    # 3. PHYSICAL FEATURES
    def _add_physical_features(self, df):

        # Hydrological risk index (core system signal)
        df["hydro_index"] = (
            df["rainfall_mm"] * 0.4 +
            df["soil_moisture_pct"] * 0.3 +
            df["river_level_m"] * 0.3
        )

        # Instability score (rate of environmental change)
        df["instability_score"] = (
            df["rainfall_mm"].diff().abs() +
            df["soil_moisture_pct"].diff().abs() +
            df["river_level_m"].diff().abs()
        )

        return df

    # 4. VIBRATION FEATURES
    def _add_vibration_features(self, df):

        df["vibration_energy"] = (
            df["vibration_x"]**2 +
            df["vibration_y"]**2 +
            df["vibration_z"]**2
        )

        return df

    # 5. IoT OPERATIONAL FEATURES
    def _add_iot_features(self, df):

        # Signal quality proxy (connectivity + power health)
        df["signal_quality"] = df["signal_strength_rssi"] / df["battery_voltage"]

        # Battery degradation rate (device stress)
        df["battery_drain_rate"] = df.groupby("device_id")["battery_voltage"].diff()

        return df

    # 6. DEVICE ENCODING
    def _encode_devices(self, df):

        df["device_id_encoded"] = df["device_id"].astype("category").cat.codes

        return df

    # 7. CLEANING (important for ML readiness)
    def _final_clean(self, df):

        # Drop rows created by lag/rolling operations
        df = df.dropna().reset_index(drop=True)

        return df

df = pd.read_csv("raw_dataset.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

fe = FeatureEngineer(window_size=5)
df_fe = fe.transform(df)

df_fe.to_csv("engineered_dataset.csv", index=False)
print("Output saved to: engineered_dataset.csv")
print("\nSample rows:")
print(df_fe.head())

print("\nClass distribution:")
print(df_fe["label"].value_counts())

print("\nMissing values:")
print(df_fe.isnull().sum())