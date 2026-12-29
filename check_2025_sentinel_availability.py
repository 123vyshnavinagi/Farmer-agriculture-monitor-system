
import os
import pandas as pd

project_dir = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
os.chdir(project_dir)

df = pd.read_csv("reports/2025_cache_diagnostic.csv")

df["NDVI"] = pd.to_numeric(df["NDVI"], errors="coerce")
df["s2_image_count"] = pd.to_numeric(
    df["s2_image_count"], errors="coerce"
)

print("\n========== SENTINEL-2 AVAILABILITY ==========")

summary = df.groupby("period").agg(
    Total_Locations=("point_id", "nunique"),
    Valid_NDVI=("NDVI", "count"),
    Missing_NDVI=("NDVI", lambda x: x.isna().sum()),
    Sentinel2_Image_Count=("s2_image_count", "first")
)

print(summary.to_string())

print("\n========== UNIQUE IMAGE COUNTS ==========")
print(
    df.groupby("period")["s2_image_count"]
    .nunique()
    .to_string()
)
