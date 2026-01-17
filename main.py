import pandas as pd
import torch
from model1_predictor import LoadPredictor
import numpy as np

# --------------------------------
# 1. Load dataset
# --------------------------------
data = pd.read_csv("data/electricity.csv")

# Handle datetime
if "datetime" in data.columns:
    data["datetime"] = pd.to_datetime(data["datetime"])

elif "Date" in data.columns and "Time" in data.columns:
    data["datetime"] = pd.to_datetime(
    data["Date"] + " " + data["Time"],
    format="%d/%m/%Y %H:%M:%S",
    errors="coerce"
)

    
else:
    raise ValueError(
        f"No datetime columns found. Available columns: {data.columns}"
    )

# Handle power column
if "Global_active_power" in data.columns:
    data["load"] = pd.to_numeric(
        data["Global_active_power"], errors="coerce"
    )
elif "load" in data.columns:
    data["load"] = pd.to_numeric(data["load"], errors="coerce")
else:
    raise ValueError(
        f"No power column found. Available columns: {data.columns}"
    )

# Clean data
data = data[["datetime", "load"]]
data.dropna(inplace=True)
data.sort_values("datetime", inplace=True)
data.reset_index(drop=True, inplace=True)

# --------------------------------
# 2. Prepare input window
# --------------------------------
WINDOW = 24   # must match training

recent_load = data["load"].values[-WINDOW:]

x = torch.tensor(
    recent_load,
    dtype=torch.float32
).unsqueeze(0).unsqueeze(-1)

# --------------------------------
# 3. Load model & predict
# --------------------------------
model = LoadPredictor()
model.load_state_dict(torch.load("model1.pth"))
model.eval()

with torch.no_grad():
    predicted_load = model(x).item()

# --------------------------------
# 4. USAGE ANALYSIS
# --------------------------------
mean_load = data["load"].mean()
std_load = data["load"].std()

if predicted_load > mean_load + std_load:
    usage_level = "HIGH"
elif predicted_load < mean_load - std_load:
    usage_level = "LOW"
else:
    usage_level = "NORMAL"

# --------------------------------
# 5. REASONING ENGINE (Explainability)
# --------------------------------
recent_trend = np.mean(np.diff(recent_load))

if usage_level == "HIGH":
    if recent_trend > 0:
        reason = "Continuous increase in recent electricity usage"
    else:
        reason = "High baseline consumption from connected appliances"

elif usage_level == "LOW":
    reason = "Reduced appliance usage or idle period detected"

else:
    reason = "Electricity usage is within normal historical range"

# --------------------------------
# 6. SUGGESTION ENGINE (Actionable)
# --------------------------------
if usage_level == "HIGH":
    suggestion = (
        "Consider switching off non‑essential appliances, "
        "rescheduling heavy loads, or using energy‑efficient modes."
    )
elif usage_level == "LOW":
    suggestion = (
        "Usage is efficient. Continue current energy consumption pattern."
    )
else:
    suggestion = (
        "Usage is normal. Minor optimization can further reduce energy bills."
    )

# --------------------------------
# 7. FINAL OUTPUT
# --------------------------------
print("\n--- SMART ENERGY ANALYSIS ---")
print(f"Predicted next load : {predicted_load:.3f} kW")
print(f"Usage level         : {usage_level}")
print(f"Reason              : {reason}")
print(f"Suggestion          : {suggestion}")
