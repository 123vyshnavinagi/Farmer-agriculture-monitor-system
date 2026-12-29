
import json
import os
import ee
import pandas as pd

# Set project directory
os.chdir(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

# Connect to Google Earth Engine
ee.Initialize(project="farmer-first-517106")

POINTS = 300

# Load the original boundary
with open("data/aspari_mandal_boundary.geojson") as f:
    boundary = json.load(f)

geometry = ee.Geometry(
    boundary["features"][0]["geometry"]
)

# Recreate the exact original cropland sampling
crop = (
    ee.ImageCollection("ESA/WorldCover/v200")
    .first()
    .select("Map")
    .eq(40)
    .selfMask()
    .rename("crop")
)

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

# Recover coordinates using the original point_id order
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

# Create coordinate DataFrame
coordinates = pd.DataFrame(records)

# Validate coordinates
assert coordinates["point_id"].nunique() == POINTS
assert coordinates["longitude"].between(-180, 180).all()
assert coordinates["latitude"].between(-90, 90).all()

# Save separately without modifying existing files
output_path = "data/sample_points_coordinates.csv"

coordinates.to_csv(
    output_path,
    index=False
)

print("\n========== COORDINATE RECOVERY ==========")
print("Total points:", len(coordinates))
print("Unique point IDs:", coordinates["point_id"].nunique())

print("\nFirst 10 coordinates:")
print(coordinates.head(10).to_string(index=False))

print("\nCoordinate summary:")
print(coordinates[["longitude", "latitude"]].describe())

print("\nSaved successfully:", output_path)
