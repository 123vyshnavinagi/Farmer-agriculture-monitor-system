
import pandas as pd
import json
import os

# Check model dataset
df = pd.read_csv("data/model_dataset.csv")

print("\n========== DATASET COLUMNS ==========")
print(df.columns.tolist())

print("\n========== LOCATION INFORMATION ==========")

possible_columns = [
    col for col in df.columns
    if any(word in col.lower() for word in [
        "latitude", "longitude", "lat", "lon", "point_id", "geometry"
    ])
]

print("Location-related columns:", possible_columns)

print("Unique sample points:", df["point_id"].nunique())

# Inspect one cached record
cache_file = "data/cache/2025_00.json"

print("\n========== CACHE LOCATION INFORMATION ==========")

if os.path.exists(cache_file):
    with open(cache_file, "r") as f:
        cache_data = json.load(f)

    print("Cache data type:", type(cache_data).__name__)

    if isinstance(cache_data, list) and len(cache_data) > 0:
        print("First cached record:")
        print(cache_data[0])

    elif isinstance(cache_data, dict):
        print("Cache keys:", list(cache_data.keys()))

else:
    print("Cache file not found:", cache_file)
