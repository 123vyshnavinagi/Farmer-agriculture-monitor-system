
import pandas as pd

df = pd.read_csv("data/model_dataset.csv")

print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\n========== MISSING VALUES BY YEAR ==========")
print(
    df.groupby("year")[
        ["NDVI", "NDWI", "rain_anomaly_mm",
         "lst_anomaly_c", "NDWI_change", "target_NDVI"]
    ].apply(lambda x: x.isna().sum())
)

print("\n========== MISSING VALUE PERCENTAGES ==========")
print((df.isna().mean() * 100).round(2))

print("\n========== DUPLICATE CHECK ==========")
duplicates = df.duplicated(
    subset=["point_id", "year", "period"]
).sum()
print("Duplicate point-period records:", duplicates)

print("\n========== VALUE RANGES ==========")
for col in [
    "NDVI", "NDWI", "rain_anomaly_mm",
    "lst_anomaly_c", "target_NDVI"
]:
    print(f"\n{col}")
    print(df[col].describe())

print("\n========== LST MISSING BY YEAR ==========")
print(
    df.groupby("year")["lst_anomaly_c"]
    .apply(lambda x: x.isna().sum())
)

print("\n========== NDWI CHANGE MISSING BY YEAR ==========")
print(
    df.groupby("year")["NDWI_change"]
    .apply(lambda x: x.isna().sum())
)

print("\n========== ROW COUNTS ==========")
print(df.groupby(["year", "split"]).size())

print("\n========== SENTINEL IMAGE COUNTS ==========")
print(df["s2_image_count"].value_counts().sort_index())

print("\n========== DATE RANGE ==========")
print("Start:", df["start_date"].min())
print("End:", df["end_date"].max())
