import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# ==========================================================
# CLIMAGUARDIOT DATASET GENERATOR
#
# Generates realistic environmental telemetry for:
#
# 0 = Normal
# 1 = Heavy Rain
# 2 = Flood Risk
# 3 = Landslide Risk
#
# Features:
# - Sensor noise
# - Missing values
# - Packet loss simulation
# - Temporal behavior
# - Borderline scenarios
# - Battery degradation
# - Signal fluctuations
#
# Output:
# raw_dataset.csv
# ==========================================================

NUM_RECORDS = 10000
NUM_DEVICES = 7

OUTPUT_FILE = "raw_dataset.csv"

# ----------------------------------------------------------
# Simulation parameters
# ----------------------------------------------------------

MISSING_RATE = 0.01
PACKET_LOSS_RATE = 0.005

START_TIME = datetime(2026, 6, 1, 0, 0, 0)

# ----------------------------------------------------------
# Device State
# Each device keeps environmental state
# that evolves over time.
# ----------------------------------------------------------

device_state = {}

for i in range(1, NUM_DEVICES + 1):

    device_id = f"DEV{i:03d}"

    device_state[device_id] = {

        "temperature": np.random.uniform(20, 25),
        "humidity": np.random.uniform(50, 70),
        "pressure": np.random.uniform(1005, 1020),

        "rainfall": np.random.uniform(0, 2),

        "soil_moisture": np.random.uniform(25, 50),

        "river_level": np.random.uniform(0.5, 1.5),

        "battery": np.random.uniform(3.8, 4.2),

        "signal": np.random.randint(-85, -50)
    }

# ----------------------------------------------------------
# Add realistic sensor noise
# ----------------------------------------------------------

def add_sensor_noise(temp,
                     humidity,
                     pressure,
                     rainfall,
                     soil,
                     river):

    temp += np.random.normal(0, 0.5)

    humidity += np.random.normal(0, 2)

    pressure += np.random.normal(0, 0.3)

    rainfall += np.random.normal(0, 0.5)

    soil += np.random.normal(0, 1.5)

    river += np.random.normal(0, 0.1)

    return (
        temp,
        humidity,
        pressure,
        rainfall,
        soil,
        river
    )

# ----------------------------------------------------------
# Missing values
# ----------------------------------------------------------

def maybe_missing(value):

    if np.random.random() < MISSING_RATE:
        return np.nan

    return value

# ----------------------------------------------------------
# Update environmental state
#
# Creates temporal progression:
#
# Rainfall
#   ->
# Soil Moisture
#   ->
# River Level
#   ->
# Flood Risk
#
# ----------------------------------------------------------

def update_state(state, scenario):

    # Environmental decay - natural dissipation
    # rainfall dissipates
    state["rainfall"] *= 0.85

    # soil dries slowly (evaporation)
    state["soil_moisture"] *= 0.995

    # river naturally decreases
    state["river_level"] *= 0.997

    if scenario == 0:

        state["rainfall"] *= 0.8

    elif scenario == 1:

        state["rainfall"] += np.random.uniform(5, 15)

    elif scenario == 2:

        state["rainfall"] += np.random.uniform(15, 30)

    elif scenario == 3:

        state["rainfall"] += np.random.uniform(10, 20)

    # rainfall influences soil moisture

    state["soil_moisture"] += state["rainfall"] * 0.03

    # soil influences river

    state["river_level"] += (
        state["soil_moisture"] * 0.002
    )

    # keep values realistic

    state["soil_moisture"] = np.clip(
        state["soil_moisture"],
        0,
        100
    )

    state["river_level"] = np.clip(
        state["river_level"],
        0,
        10
    )

    # atmospheric conditions

    state["humidity"] += np.random.uniform(-1, 2)

    state["temperature"] += np.random.uniform(-0.3, 0.3)

    state["pressure"] += np.random.uniform(-1, 1)

# ----------------------------------------------------------
# Scenario labeling
# ----------------------------------------------------------

def determine_label(rainfall,
                    soil,
                    river,
                    vibration):

    # Landslide: requires high vibration AND saturated soil
    if vibration > 0.4 and soil > 80:

        return 3

    # Flood: requires multiple indicators - heavy rain, saturated soil, elevated river
    if rainfall > 40 and soil > 60 and river > 2.5:

        return 2

    # Heavy rain: significant rainfall event
    if rainfall > 30:

        return 1

    return 0

# ----------------------------------------------------------
# Dataset generation
# ----------------------------------------------------------

rows = []

scenario_weights = [
    0.55,
    0.20,
    0.15,
    0.10
]

for i in range(NUM_RECORDS):

    timestamp = START_TIME + timedelta(minutes=5 * i)

    device_id = random.choice(
        list(device_state.keys())
    )

    state = device_state[device_id]

    scenario = np.random.choice(
        [0, 1, 2, 3],
        p=scenario_weights
    )

    # simulate evolving environment

    update_state(state, scenario)

    temperature = state["temperature"]
    humidity = state["humidity"]
    pressure = state["pressure"]

    rainfall = state["rainfall"]

    soil = state["soil_moisture"]

    river = state["river_level"]

    # wind

    wind_speed = np.random.uniform(0, 20)

    # vibration

    if scenario == 3:

        vibration_x = np.random.uniform(0.3, 1.0)
        vibration_y = np.random.uniform(0.3, 1.0)
        vibration_z = np.random.uniform(0.3, 1.0)

    else:

        vibration_x = np.random.normal(0, 0.03)
        vibration_y = np.random.normal(0, 0.03)
        vibration_z = np.random.normal(0, 0.03)

    # Borderline examples

    if np.random.random() < 0.05:

        rainfall = np.random.uniform(25, 40)

        river = np.random.uniform(2, 4)

    # Add sensor noise

    (
        temperature,
        humidity,
        pressure,
        rainfall,
        soil,
        river
    ) = add_sensor_noise(
        temperature,
        humidity,
        pressure,
        rainfall,
        soil,
        river
    )

    # Missing data simulation

    humidity = maybe_missing(humidity)

    soil = maybe_missing(soil)

    # Packet loss simulation

    if np.random.random() < PACKET_LOSS_RATE:
        continue

    # Battery drain

    state["battery"] -= np.random.uniform(
        0.00005,
        0.0005
    )

    state["battery"] = max(
        state["battery"],
        3.3
    )

    # Signal fluctuations

    signal = state["signal"] + np.random.randint(
        -5,
        5
    )

    vibration_mag = np.sqrt(
        vibration_x**2 +
        vibration_y**2 +
        vibration_z**2
    )

    label = determine_label(
        rainfall,
        soil if not pd.isna(soil) else 50,
        river,
        vibration_mag
    )

    rows.append([

        timestamp,
        device_id,

        round(temperature, 2),

        humidity,

        round(pressure, 2),

        round(rainfall, 2),

        soil,

        round(river, 2),

        round(wind_speed, 2),

        round(vibration_x, 4),
        round(vibration_y, 4),
        round(vibration_z, 4),

        round(state["battery"], 2),

        signal,

        label
    ])

# ----------------------------------------------------------
# Save dataset
# ----------------------------------------------------------

columns = [

    "timestamp",
    "device_id",

    "temperature_c",
    "humidity_pct",
    "pressure_hpa",

    "rainfall_mm",

    "soil_moisture_pct",

    "river_level_m",

    "wind_speed_mps",

    "vibration_x",
    "vibration_y",
    "vibration_z",

    "battery_voltage",

    "signal_strength_rssi",

    "label"
]

df = pd.DataFrame(
    rows,
    columns=columns
)

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(f"\nDataset saved to: {OUTPUT_FILE}")
print("\nSample rows:")
print(df.head())

print("\nClass distribution:")
print(df["label"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())