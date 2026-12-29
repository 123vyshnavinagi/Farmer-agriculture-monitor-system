
import json
import os
import pandas as pd

# Move to project root
project_dir = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
os.chdir(project_dir)

# Load all 2025 cached periods
rows = []

for period in range(11):
    path = f"data/cache/2025_{period:02d}.json"

    if not os.path.exists(path):
        print(f"Missing cache file: {path}")
        continue

    with open(path, "r") as f:
        data = json.load(f)

    for feature in data:
        properties = feature.get("properties", feature)
        rows.append(properties)

df = pd.DataFrame(rows)

if df.empty:
    raise SystemExit("No cached records found.")

df["point_id"] = pd.to_numeric(
    df["point_id"], errors="coerce"
)

df["period"] = pd.to_numeric(
    df["period"], errors="coerce"
)

df["NDVI"] = pd.to_numeric(
    df["NDVI"], errors="coerce"
)

# Load the 300 verified sample point IDs
coordinates = pd.read_csv(
    "data/sample_points_coordinates.csv"
)

all_ids = set(coordinates["point_id"].astype(int))

# Analyse cached NDVI coverage
print("\n========== 2025 CACHE ANALYSIS ==========")

print("Total cached records:", len(df))
print("Unique cached locations:", df["point_id"].nunique())

print("\nRecords per period:")
print(df.groupby("period").size().sort_index())

print("\nValid NDVI records per period:")
print(
    df.groupby("period")["NDVI"]
    .count()
    .sort_index()
)

# Identify locations without any valid NDVI
valid_ids = set(
    df.loc[df["NDVI"].notna(), "point_id"].dropna().astype(int)
)

missing_ids = sorted(all_ids - valid_ids)

print("\nLocations with no valid NDVI in any period:")
print("Count:", len(missing_ids))
print(missing_ids)

# Save diagnostic report
df.to_csv(
    "reports/2025_cache_diagnostic.csv",
    index=False
)

print("\nDiagnostic file saved:")
print("reports/2025_cache_diagnostic.csv")
