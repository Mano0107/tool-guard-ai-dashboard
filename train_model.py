# ==========================================
# INDUSTRIAL HYBRID DIGITAL TWIN
# ADVANCED ML + PHYSICS MODEL
# ==========================================

import os
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import MinMaxScaler

# ==========================================
# 1️⃣ LOAD SENSOR DATA (NO TOOL WEAR)
# ==========================================

data = pd.read_excel("Final_Industrial_Pillar_Drill_Dataset.xlsx")

print("Dataset Loaded Successfully")
print(data.head())

# ==========================================
# 2️⃣ PHYSICS-BASED TOOL WEAR MODEL
# ==========================================

n = len(data)
tool_wear = np.zeros(n)

k = 1e-6              # wear coefficient
alpha = 1.3           # torque exponent
beta = 1.1            # vibration exponent
gamma = 1.05          # temperature exponent

for i in range(1, n):

    fatigue_factor = 1 + (tool_wear[i-1] / 100)**2

    wear_increment = (
        k *
        (data["torque"][i] ** alpha) *
        (data["vibration"][i] ** beta) *
        (data["temperature"][i] ** gamma) *
        fatigue_factor
    )

    tool_wear[i] = tool_wear[i-1] + wear_increment

# Normalize wear to 0–100
tool_wear = 100 * (tool_wear / tool_wear.max())
data["tool_wear"] = tool_wear

# ==========================================
# 3️⃣ CALCULATE WEAR RATE (TARGET FOR ML)
# ==========================================

data["wear_rate"] = data["tool_wear"].diff().fillna(0)

# ==========================================
# 4️⃣ FEATURE SELECTION
# ==========================================

features = [
    "rpm",
    "feed_rate",
    "torque",
    "vibration",
    "temperature",
    "acoustic_emission"
]

X = data[features]
y = data["wear_rate"]

# ==========================================
# 5️⃣ TIME-BASED SPLIT
# ==========================================

split_index = int(len(data) * 0.8)

X_train = X.iloc[:split_index]
X_test  = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test  = y.iloc[split_index:]

print("\nTime-based split completed")

# ==========================================
# 6️⃣ SCALING
# ==========================================

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ==========================================
# 7️⃣ ADVANCED ML MODEL
# ==========================================

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_split=5,
    random_state=42
)

model.fit(X_train_scaled, y_train)

# ==========================================
# 8️⃣ WEAR RATE PERFORMANCE
# ==========================================

predicted_wear_rate = model.predict(X_test_scaled)

print("\n--- WEAR RATE PERFORMANCE ---")
print("MAE:", mean_absolute_error(y_test, predicted_wear_rate))
print("R2:", r2_score(y_test, predicted_wear_rate))

# ==========================================
# 9️⃣ RECONSTRUCT TOOL WEAR
# ==========================================

predicted_wear = []
current_wear = data["tool_wear"].iloc[split_index-1]

for rate in predicted_wear_rate:
    current_wear += rate
    predicted_wear.append(current_wear)

actual_wear = data["tool_wear"].iloc[split_index:].values

print("\n--- RECONSTRUCTED TOOL WEAR ---")
print("MAE:", mean_absolute_error(actual_wear, predicted_wear))
print("R2:", r2_score(actual_wear, predicted_wear))

# ==========================================
# 🔟 TIME SERIES CROSS VALIDATION
# ==========================================

tscv = TimeSeriesSplit(n_splits=5)
cv_scores = cross_val_score(model, scaler.transform(X), y, cv=tscv)

print("\nTimeSeries CV Mean R2:", np.mean(cv_scores))

# ==========================================
# 1️⃣1️⃣ INDUSTRIAL RUL CALCULATION
# ==========================================

failure_threshold = 100.0

latest_wear = predicted_wear[-1]
latest_wear_rate = max(predicted_wear_rate[-1], 1e-6)

remaining_margin = failure_threshold - latest_wear
RUL_cycles = max(0, remaining_margin / latest_wear_rate)

# ==========================================
# 1️⃣2️⃣ INDUSTRIAL DEFECT RISK INDEX
# ==========================================

def normalize(val, min_val, max_val):
    return (val - min_val) / (max_val - min_val + 1e-6)

latest_vib = data["vibration"].iloc[-1]
latest_temp = data["temperature"].iloc[-1]
latest_torque = data["torque"].iloc[-1]

wear_norm = normalize(latest_wear, 0, 100)
vib_norm = normalize(latest_vib, data["vibration"].min(), data["vibration"].max())
temp_norm = normalize(latest_temp, data["temperature"].min(), data["temperature"].max())
torque_norm = normalize(latest_torque, data["torque"].min(), data["torque"].max())

risk_score = (
    0.4 * wear_norm +
    0.2 * vib_norm +
    0.2 * temp_norm +
    0.2 * torque_norm
)

if risk_score < 0.4:
    defect_risk = "LOW"
elif risk_score < 0.7:
    defect_risk = "MEDIUM"
else:
    defect_risk = "HIGH"

# ==========================================
# 1️⃣3️⃣ HEALTH INDEX
# ==========================================

health_index = max(0, 100 - latest_wear)

if health_index > 70:
    health_state = "Healthy"
elif health_index > 40:
    health_state = "Warning"
else:
    health_state = "Critical"

# ==========================================
# 1️⃣4️⃣ PRINT FINAL OUTPUT
# ==========================================

print("\n--- FINAL DASHBOARD OUTPUT ---")
print("Predicted Wear:", latest_wear)
print("RUL (cycles):", RUL_cycles)
print("Health Index:", health_index)
print("Health State:", health_state)
print("Defect Risk:", defect_risk)
print("Risk Score:", risk_score)

# ==========================================
# 1️⃣5️⃣ SAVE MODEL
# ==========================================

os.makedirs("models", exist_ok=True)

joblib.dump((model, scaler), "models/hybrid_digital_twin.pkl")

print("\nModel Saved Successfully")