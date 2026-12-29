
import json
import os
import pandas as pd

project_dir = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
os.chdir(project_dir)

rows = []

for period in range(11):
    path = f"data/cache/2025_{period:02d}.json"

    with open(path, "r") as f:
        data = json.load(f)

    for feature in data:
        properties = feature.get("properties", feature)
        rows.append(properties)

df = pd.DataFrame(rows)

df["point_id"] = pd.to_numeric(df["point_id"])
df["period"] = pd.to_numeric(df["period"])
df["NDVI"] = pd.to_numeric(df["NDVI"], errors="coerce")

# Find locations with valid NDVI in consecutive periods
valid = df[df["NDVI"].notna()]

valid_pairs = set()

for point_id, group in valid.groupby("point_id"):
    periods = set(group["period"].astype(int))

    for period in periods:
        if period + 1 in periods:
            valid_pairs.add(int(point_id))

all_ids = set(range(300))

missing_pair_ids = sorted(all_ids - valid_pairs)

print("\n========== CONSECUTIVE NDVI CHECK ==========")
print("Total sample locations:", len(all_ids))
print("Locations with consecutive valid NDVI:", len(valid_pairs))
print("Locations without consecutive valid NDVI:", len(missing_pair_ids))
print("\nMissing location IDs:")
print(missing_pair_ids)
