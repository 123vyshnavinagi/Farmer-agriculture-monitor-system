import pandas as pd

df = pd.read_csv("data/ndvi_2025_predictions.csv")

print("========== 2025 PREDICTION AUDIT ==========")

print("Total rows:", len(df))
print("Unique locations:", df["point_id"].nunique())

print("\nPeriods:", sorted(df["period"].unique()))

print("\nDuplicate location-period records:",
      df.duplicated(["point_id", "year", "period"]).sum())

print("\nMissing values:")
print(df.isnull().sum())

print("\nActual NDVI range:")
print(df["actual_NDVI"].min(), "to", df["actual_NDVI"].max())

print("\nPredicted NDVI range:")
print(df["predicted_NDVI"].min(), "to", df["predicted_NDVI"].max())

print("\nBaseline NDVI range:")
print(df["baseline_NDVI"].min(), "to", df["baseline_NDVI"].max())

print("\nRecords per location:")
print(df.groupby("point_id").size().describe())

print("\n========== AUDIT COMPLETE ==========")