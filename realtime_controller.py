# ==========================================================
# INDUSTRIAL HYBRID DIGITAL TWIN CONTROLLER
# Pillar Drill – Final Competition Version
# ==========================================================

import time
import pandas as pd
import joblib
import numpy as np
import os
from collections import deque

# ==========================================================
# 1️⃣ LOAD TRAINED MODEL
# ==========================================================

print("Initializing Industrial Hybrid Digital Twin...")

model, scaler = joblib.load("models/hybrid_digital_twin.pkl")

# ==========================================================
# 2️⃣ LOAD SENSOR DATASET
# ==========================================================

data = pd.read_excel("Final_Industrial_Pillar_Drill_Dataset.xlsx")

features = [
    "rpm",
    "feed_rate",
    "torque",
    "vibration",
    "temperature",
    "acoustic_emission"
]

# ==========================================================
# 3️⃣ INDUSTRIAL CONSTANTS
# ==========================================================

# Wear thresholds (industry safety margins)
FAILURE_THRESHOLD = 85
CRITICAL_THRESHOLD = 75
WARNING_THRESHOLD = 60

# RUL thresholds
RUL_CRITICAL = 100
RUL_WARNING = 500
RUL_PLAN = 1500

# Physics limits
MAX_WEAR_RATE = 0.12
FAILURE_LIMIT = 100

# Sensor limits
VIBRATION_LIMIT = 0.45
TEMP_LIMIT = 75

# Rolling window for smoothing
wear_rate_window = deque(maxlen=20)

# ==========================================================
# 4️⃣ INITIAL CONDITIONS
# ==========================================================

current_wear = 0.0
previous_wear = 0.0

# Create prediction folder
os.makedirs("predictions", exist_ok=True)

# Optional: clear old log at start
log_file = "predictions/full_log.csv"
if os.path.exists(log_file):
    os.remove(log_file)

print("Starting Industrial Real-Time Simulation...\n")

# ==========================================================
# 5️⃣ REAL-TIME LOOP
# ==========================================================

for i in range(len(data)):

    # ----------------------------------------
    # Extract current sensor row
    # ----------------------------------------
    row = data.iloc[i:i+1][features]
    row_scaled = scaler.transform(row)

    # ----------------------------------------
    # ML Wear Rate Prediction
    # ----------------------------------------
    predicted_wear_rate = model.predict(row_scaled)[0]

    # ----------------------------------------
    # PHYSICS CONSTRAINT LAYER
    # ----------------------------------------

    # Clamp unrealistic prediction
    predicted_wear_rate = max(0, min(predicted_wear_rate, MAX_WEAR_RATE))

    # Temperature acceleration (Arrhenius-inspired)
    temperature = data["temperature"].iloc[i]
    temp_factor = np.exp((temperature - 40) / 50)
    adjusted_wear_rate = predicted_wear_rate * temp_factor

    # Saturation effect near failure
    saturation_factor = 1 - (current_wear / FAILURE_LIMIT)
    saturation_factor = max(saturation_factor, 0.2)
    adjusted_wear_rate *= saturation_factor

    # ----------------------------------------
    # Wear Accumulation
    # ----------------------------------------

    current_wear += adjusted_wear_rate

    # Wear cannot decrease
    current_wear = max(current_wear, previous_wear)
    current_wear = min(current_wear, FAILURE_LIMIT)

    previous_wear = current_wear

    # ----------------------------------------
    # Trend Monitoring (Acceleration Detection)
    # ----------------------------------------

    wear_rate_window.append(adjusted_wear_rate)
    avg_wear_rate = np.mean(wear_rate_window)

    acceleration_factor = 1.0
    if avg_wear_rate > 0:
        acceleration_factor = adjusted_wear_rate / avg_wear_rate

    # ----------------------------------------
    # Smoothed RUL Calculation
    # ----------------------------------------

    safe_rate = max(avg_wear_rate, 1e-6)
    remaining_margin = FAILURE_THRESHOLD - current_wear
    RUL_cycles = int(max(0, remaining_margin / safe_rate))

    # ----------------------------------------
    # Health Index
    # ----------------------------------------

    health_index = max(0, 100 - current_wear)

    # ----------------------------------------
    # Sensor Anomaly Detection
    # ----------------------------------------

    vibration = data["vibration"].iloc[i]
    torque = data["torque"].iloc[i]

    anomaly_flag = False

    if vibration > VIBRATION_LIMIT:
        anomaly_flag = True

    if temperature > TEMP_LIMIT:
        anomaly_flag = True

    # ----------------------------------------
    # INDUSTRIAL DECISION ENGINE
    # ----------------------------------------

    if current_wear >= FAILURE_THRESHOLD or RUL_cycles < RUL_CRITICAL:
        system_state = "FAILURE"

    elif (current_wear >= CRITICAL_THRESHOLD or
          RUL_cycles < RUL_WARNING or
          anomaly_flag):
        system_state = "CRITICAL"

    elif current_wear >= WARNING_THRESHOLD or RUL_cycles < RUL_PLAN:
        system_state = "WARNING"

    else:
        system_state = "NORMAL"

    # ----------------------------------------
    # INDUSTRIAL RISK STACKING
    # ----------------------------------------

    risk_score = 0

    # Wear severity
    if current_wear > 75:
        risk_score += 3
    elif current_wear > 60:
        risk_score += 2

    # RUL severity
    if RUL_cycles < 500:
        risk_score += 3
    elif RUL_cycles < 1500:
        risk_score += 2

    # Sensor anomaly
    if anomaly_flag:
        risk_score += 2

    # Acceleration anomaly
    if acceleration_factor > 1.5:
        risk_score += 2

    if risk_score >= 6:
        risk_level = "HIGH"
    elif risk_score >= 3:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    # ----------------------------------------
    # SAVE OUTPUT (HYBRID STORAGE)
    # ----------------------------------------
    
    output = pd.DataFrame({
        "Cycle": [i + 1],
        "Predicted_Wear": [current_wear],
        "Adjusted_Wear_Rate": [adjusted_wear_rate],
        "RUL_Cycles": [RUL_cycles],
        "Health_Index": [health_index],
        "System_State": [system_state],
        "Risk_Level": [risk_level],
        "Acceleration_Factor": [acceleration_factor]
    })

    # 1️⃣ Live file (for MATLAB)
    output.to_csv("prediction_output.csv", index=False)

    # 2️⃣ Full lifecycle log
    if not os.path.exists(log_file):
        output.to_csv(log_file, index=False)
    else:
        output.to_csv(log_file, mode='a', header=False, index=False)

    # ----------------------------------------
    # Console Display
    # ----------------------------------------

    print(
        f"Cycle {i+1:4d} | "
        f"Wear: {current_wear:6.2f} | "
        f"RUL: {RUL_cycles:8.2f} | "
        f"Health: {health_index:6.2f} | "
        f"State: {system_state:9s} | "
        f"Risk: {risk_level}"
    )

    # ----------------------------------------
    # Auto Stop Condition
    # ----------------------------------------

    if system_state == "FAILURE":
        print("\n⚠ Industrial Failure Condition Reached. Stopping Simulation.")
        break

    time.sleep(0.05)

print("\nIndustrial Simulation Finished.")