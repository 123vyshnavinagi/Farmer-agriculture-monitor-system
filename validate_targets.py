import json
import os
import numpy as np
import pandas as pd

# Load final dataset
df = pd.read_csv("data/model_dataset.csv")

# Load original cached satellite data
cache_data = {}

for filename in os.listdir("data/cache"):
    if not filename.endswith(".json"):
        continue

    with open(os.path.join("data/cache", filename)) as f:
        records = json.load(f)

    for record in records:
        key = (
            int(record["point_id"]),
            int(record["year"]),
            int(record["period"])
        )

        cache_data[key] = record.get("NDVI")

# Compare target against actual next-period NDVI
checked = 0
mismatches = []

for _, row in df.iterrows():

    key = (
        int(row["point_id"]),
        int(row["year"]),
        int(row["period"]) + 1
    )

    expected = cache_data.get(key)

    if expected is None:
        mismatches.append(key)
        continue

    if not np.isclose(
        row["target_NDVI"],
        expected,
        atol=1e-6
    ):
        mismatches.append(key)
    else:
        checked += 1

print("\n========== TARGET VALIDATION ==========")
print("Dataset rows:", len(df))
print("Correct targets:", checked)
print("Mismatches or missing next-period values:", len(mismatches))

if len(mismatches) == 0:
    print("\nTARGET VALIDATION PASSED")
else:
    print("\nTARGET VALIDATION FAILED")
    print("First mismatches:", mismatches[:10])