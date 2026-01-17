import pandas as pd

def analyze_usage(predicted_load):
    data = pd.read_csv("data/electricity.csv")

    mean = data["Global_active_power"].mean()
    std = data["Global_active_power"].std()

    if predicted_load > mean + std:
        level = "HIGH"
        reason = "Electricity usage is higher than normal."
        suggestion = "Reduce AC usage during peak hours."
    else:
        level = "NORMAL"
        reason = "Electricity usage is within normal range."
        suggestion = "Usage is efficient."

    return level, reason, suggestion