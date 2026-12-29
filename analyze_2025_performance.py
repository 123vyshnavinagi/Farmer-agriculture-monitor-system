
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("data/ndvi_2025_predictions.csv")

# Calculate prediction errors
df["rf_error"] = (
    df["actual_NDVI"] - df["predicted_NDVI"]
)

df["baseline_error"] = (
    df["actual_NDVI"] - df["baseline_NDVI"]
)

df["rf_absolute_error"] = df["rf_error"].abs()
df["baseline_absolute_error"] = df["baseline_error"].abs()

print("\n========== OVERALL COMPARISON ==========")

print("Random Forest MAE:",
      round(df["rf_absolute_error"].mean(), 4))

print("Baseline MAE:",
      round(df["baseline_absolute_error"].mean(), 4))

print("\nRandom Forest RMSE:",
      round(np.sqrt((df["rf_error"] ** 2).mean()), 4))

print("Baseline RMSE:",
      round(np.sqrt((df["baseline_error"] ** 2).mean()), 4))

print("\nRandom Forest R2:",
      round(r2_score(df["actual_NDVI"],
                     df["predicted_NDVI"]), 4))

print("Baseline R2:",
      round(r2_score(df["actual_NDVI"],
                     df["baseline_NDVI"]), 4))

print("\n========== PERIOD-WISE PERFORMANCE ==========")

period_results = df.groupby("period").agg(
    records=("actual_NDVI", "count"),
    rf_MAE=("rf_absolute_error", "mean"),
    baseline_MAE=("baseline_absolute_error", "mean")
).round(4)

period_results["RF_improvement"] = (
    period_results["baseline_MAE"]
    - period_results["rf_MAE"]
).round(4)

print(period_results.to_string())

print("\n========== ERROR SUMMARY ==========")

print("Random Forest mean error:",
      round(df["rf_error"].mean(), 4))

print("Baseline mean error:",
      round(df["baseline_error"].mean(), 4))

print("\n========== PREDICTION RANGE ==========")

print(df[
    ["actual_NDVI", "predicted_NDVI", "baseline_NDVI"]
].describe().round(4))
