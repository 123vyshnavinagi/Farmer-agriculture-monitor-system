
import os
import pandas as pd

# Move to project root
project_dir = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
os.chdir(project_dir)

# Load diagnostic data
df = pd.read_csv("reports/2025_cache_diagnostic.csv")

df["point_id"] = pd.to_numeric(df["point_id"])
df["period"] = pd.to_numeric(df["period"])
df["NDVI"] = pd.to_numeric(df["NDVI"], errors="coerce")

# Previously identified 42 locations
missing_ids = [
    20, 24, 36, 38, 44, 45, 67, 73, 82, 91, 94,
    101, 102, 108, 117, 132, 134, 135, 136, 150,
    152, 157, 163, 164, 167, 168, 175, 182, 184,
    186, 192, 194, 221, 222, 230, 234, 239, 275,
    281, 286, 296, 297
]

# Show NDVI availability for each missing location
subset = df[df["point_id"].isin(missing_ids)]

availability = (
    subset.pivot_table(
        index="point_id",
        columns="period",
        values="NDVI",
        aggfunc="first"
    )
    .reindex(index=missing_ids, columns=range(11))
)

# Convert to readable availability indicators
availability_status = availability.notna().replace({
    True: "VALID",
    False: "MISSING"
})

print("\n========== 42 LOCATION NDVI AVAILABILITY ==========")
print(availability_status.to_string())

print("\n========== VALID PERIOD COUNT ==========")
print(availability.notna().sum(axis=1).to_string())

# Save results
availability_status.to_csv(
    "reports/42_missing_location_period_status.csv"
)

print("\nReport saved:")
print("reports/42_missing_location_period_status.csv")
