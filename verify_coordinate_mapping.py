
import pandas as pd
import numpy as np

# Load recovered coordinates and reproducibility results
recovered = pd.read_csv(
    "data/sample_points_coordinates.csv"
)

reproduced = pd.read_csv(
    "data/coordinate_reproducibility_check.csv"
)

# Check point counts
print("Recovered points:", len(recovered))
print("Reproduced points:", len(reproduced))

# Check unique IDs
print(
    "Unique recovered IDs:",
    recovered["point_id"].nunique()
)

# Check missing and duplicate IDs
print(
    "Duplicate recovered IDs:",
    recovered["point_id"].duplicated().sum()
)

print(
    "Duplicate reproduced IDs:",
    reproduced["point_id"].duplicated().sum()
)

# Compare point IDs
id_match = (
    set(recovered["point_id"])
    == set(reproduced["point_id"])
)

# Compare coordinates
comparison = recovered.merge(
    reproduced,
    on="point_id",
    how="outer",
    indicator=True
)

comparison["longitude_difference"] = (
    comparison["longitude"]
    - comparison["longitude_run1"]
).abs()

comparison["latitude_difference"] = (
    comparison["latitude"]
    - comparison["latitude_run1"]
).abs()

coordinates_match = (
    (comparison["_merge"] == "both").all()
    and (
        comparison["longitude_difference"] < 1e-10
    ).all()
    and (
        comparison["latitude_difference"] < 1e-10
    ).all()
)

print("\n========== FINAL COORDINATE VERIFICATION ==========")
print("All point IDs match:", id_match)
print("All coordinates match:", coordinates_match)

if id_match and coordinates_match:
    print("\nRESULT: Recovered coordinates match the reproducibility check.")
else:
    print("\nRESULT: Mismatch detected. Investigate before proceeding.")
