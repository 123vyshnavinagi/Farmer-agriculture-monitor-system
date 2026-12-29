
import json
import os
import ee
import pandas as pd
import numpy as np

# Set project directory
os.chdir(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

# Connect to Google Earth Engine
ee.Initialize(project="farmer-first-517106")

POINTS = 300

# Load original Aspari Mandal boundary
with open("data/aspari_mandal_boundary.geojson") as f:
    boundary = json.load(f)

geometry = ee.Geometry(
    boundary["features"][0]["geometry"]
)

# Recreate original cropland image
crop = (
    ee.ImageCollection("ESA/WorldCover/v200")
    .first()
    .select("Map")
    .eq(40)
    .selfMask()
    .rename("crop")
)

def get_sample_coordinates():

    sampled = crop.stratifiedSample(
        numPoints=POINTS,
        classBand="crop",
        region=geometry,
        scale=10,
        seed=42,
        geometries=True
    ).getInfo()["features"]

    if len(sampled) != POINTS:
        raise ValueError(
            f"Expected {POINTS} points, got {len(sampled)}"
        )

    records = []

    for i, feature in enumerate(sampled):
        longitude, latitude = (
            feature["geometry"]["coordinates"]
        )

        records.append({
            "point_id": i,
            "longitude": longitude,
            "latitude": latitude
        })

    return pd.DataFrame(records)


print("\nRunning sampling execution 1...")
sample_1 = get_sample_coordinates()

print("Running sampling execution 2...")
sample_2 = get_sample_coordinates()

# Compare coordinates in the returned order
comparison = sample_1.merge(
    sample_2,
    on="point_id",
    suffixes=("_run1", "_run2")
)

comparison["longitude_difference"] = (
    comparison["longitude_run1"]
    - comparison["longitude_run2"]
).abs()

comparison["latitude_difference"] = (
    comparison["latitude_run1"]
    - comparison["latitude_run2"]
).abs()

comparison["same_coordinates"] = (
    (comparison["longitude_difference"] < 1e-10)
    & (comparison["latitude_difference"] < 1e-10)
)

matching_points = comparison["same_coordinates"].sum()

print("\n========== REPRODUCIBILITY RESULTS ==========")

print("Points in execution 1:", len(sample_1))
print("Points in execution 2:", len(sample_2))

print("Matching coordinates in same order:", matching_points)

print(
    "Maximum longitude difference:",
    comparison["longitude_difference"].max()
)

print(
    "Maximum latitude difference:",
    comparison["latitude_difference"].max()
)

if matching_points == POINTS:
    print("\nRESULT: Both executions returned identical coordinates in the same order.")
else:
    print("\nRESULT: Coordinate ordering or sampling differs.")

# Save comparison separately
comparison.to_csv(
    "data/coordinate_reproducibility_check.csv",
    index=False
)

print("\nComparison saved:")
print("data/coordinate_reproducibility_check.csv")
