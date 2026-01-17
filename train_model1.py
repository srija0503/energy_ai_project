import pandas as pd
import torch
import torch.nn as nn
import numpy as np
from model1_predictor import LoadPredictor

# =========================
# 1. Load and clean data
# =========================

# Make sure this filename EXACTLY matches what is inside data/
data = pd.read_csv("data/electricity.csv")

# Select only the load column (Model-1 Phase-1 uses ONLY load)
load_series = data["Global_active_power"]

# Convert to numeric and remove bad rows
load_series = pd.to_numeric(load_series, errors="coerce")
load_series = load_series.dropna()

values = load_series.values


# =========================
# 2. Create time-series dataset
# =========================

def create_dataset(series, window=24):
    X, y = [], []
    for i in range(len(series) - window):
        X.append(series[i:i + window])
        y.append(series[i + window])
    return X, y

X, y = create_dataset(values, window=24)


# =========================
# 3. Convert to PyTorch tensors
# =========================



X = np.array(X)
y = np.array(y)

X = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)



# =========================
# 4. Create model
# =========================

model = LoadPredictor()


# =========================
# 5. Training setup
# =========================

loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


# =========================
# 6. Training loop
# =========================

epochs = 200

for epoch in range(epochs):
    prediction = model(X)
    loss = loss_fn(prediction, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 20 == 0:
        print(f"Epoch {epoch} | Loss: {loss.item():.4f}")


# =========================
# 7. Save model
# =========================

torch.save(model.state_dict(), "model1.pth")
print("✅ Model trained and saved successfully!")
