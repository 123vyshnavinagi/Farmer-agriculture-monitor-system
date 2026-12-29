
import os
import json
import pandas as pd
import ee
from datetime import date, timedelta

# --------------------------------------------------
# 1. PROJECT SETUP
# --------------------------------------------------

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

os.chdir(PROJECT_DIR)

ee.Initialize(project="farmer-first-517106")

print("Google Earth Engine connected successfully!")

# --------------------------------------------------
# 2. LOAD SAMPLE COORDINATES
# --------------------------------------------------

coordinates_path = os.path.join(
    "data",
    "sample_points_coordinates.csv"
)

coordinates = pd.read_csv(coordinates_path)

required_columns = [
    "point_id",
    "longitude",
    "latitude"
]

if not all(
    column in coordinates.columns
    for column in required_columns
):
    raise ValueError(
        "Coordinate CSV must contain: "
        "point_id, longitude, latitude"
    )

missing_ids = [
    20, 24, 36, 38, 44, 45, 67, 73, 82, 91,
    94, 101, 102, 108, 117, 132, 134, 135,
    136, 150, 152, 157, 163, 164, 167, 168,
    175, 182, 184, 186, 192, 194, 221, 222,
    230, 234, 239, 275, 281, 286, 296, 297
]

missing_points = coordinates[
    coordinates["point_id"].isin(missing_ids)
].copy()

if len(missing_points) != 42:
    raise ValueError(
        f"Expected 42 locations, found {len(missing_points)}"
    )

if missing_points[
    ["longitude", "latitude"]
].isnull().any().any():
    raise ValueError(
        "Missing coordinates found in the CSV."
    )

points = ee.FeatureCollection([
    ee.Feature(
        ee.Geometry.Point([
            float(row["longitude"]),
            float(row["latitude"])
        ]),
        {"point_id": int(row["point_id"])}
    )
    for _, row in missing_points.iterrows()
])

print("Missing locations loaded:", len(missing_points))

# --------------------------------------------------
# 3. LOAD ASPARI BOUNDARY
# --------------------------------------------------

boundary_path = os.path.join(
    "data",
    "aspari_mandal_boundary.geojson"
)

with open(boundary_path, "r") as file:
    boundary_data = json.load(file)

# Rebuild features without importing original IDs
if boundary_data["type"] == "FeatureCollection":

    boundary_features = []

    for feature in boundary_data["features"]:

        if feature.get("geometry") is None:
            continue

        clean_feature = ee.Feature(
            ee.Geometry(feature["geometry"])
        )

        boundary_features.append(clean_feature)

    if not boundary_features:
        raise ValueError(
            "No valid geometries found in boundary GeoJSON."
        )

    boundary = ee.FeatureCollection(
        boundary_features
    ).geometry()

elif boundary_data["type"] == "Feature":

    boundary = ee.Geometry(
        boundary_data["geometry"]
    )

else:

    boundary = ee.Geometry(boundary_data)

print("Aspari boundary loaded successfully!")

# --------------------------------------------------
# 4. SENTINEL-2 CLOUD MASK AND NDVI
# --------------------------------------------------

def prepare_sentinel_image(image):

    scl = image.select("SCL")

    mask = (
        scl.neq(0)
        .And(scl.neq(1))
        .And(scl.neq(3))
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )

    nir = image.select("B8")
    red = image.select("B4")

    ndvi = (
        nir.subtract(red)
        .divide(nir.add(red))
        .rename("NDVI")
        .updateMask(mask)
    )

    return ndvi.copyProperties(
        image,
        ["system:time_start"]
    )

# --------------------------------------------------
# 5. CHECK ALL 11 PERIODS OF 2025
# --------------------------------------------------

START_DATE = date(2025, 6, 1)
END_DATE = date(2025, 11, 1)

results = []

for period in range(11):

    period_start = START_DATE + timedelta(
        days=period * 14
    )

    period_end = min(
        period_start + timedelta(days=14),
        END_DATE
    )

    print(
        f"\nChecking period {period}: "
        f"{period_start} to {period_end}"
    )

    collection = (
        ee.ImageCollection(
            "COPERNICUS/S2_SR_HARMONIZED"
        )
        .filterBounds(boundary)
        .filterDate(
            period_start.isoformat(),
            period_end.isoformat()
        )
        .map(prepare_sentinel_image)
    )

    image_count = collection.size().getInfo()

    if image_count == 0:

        print("No Sentinel-2 images in this period.")

        for point_id in missing_ids:

            results.append({
                "point_id": point_id,
                "period": period,
                "start_date": str(period_start),
                "end_date": str(period_end),
                "sentinel_image_count": 0,
                "valid_image_count": 0,
                "NDVI": None
            })

        continue

    # Median NDVI for the period
    median_ndvi = collection.median()

    # Number of valid, unmasked NDVI observations
    valid_count = (
        collection.count()
        .rename("valid_image_count")
    )

    combined = median_ndvi.addBands(valid_count)

    # Extract values at the 42 missing locations
    sampled = combined.reduceRegions(
        collection=points,
        reducer=ee.Reducer.first(),
        scale=10,
        tileScale=4
    )

    features = sampled.getInfo()["features"]

    for feature in features:

        properties = feature["properties"]

        results.append({
            "point_id": int(properties["point_id"]),
            "period": period,
            "start_date": str(period_start),
            "end_date": str(period_end),
            "sentinel_image_count": image_count,
            "valid_image_count": properties.get(
                "valid_image_count"
            ),
            "NDVI": properties.get("NDVI")
        })

    print(
        "Regional Sentinel-2 images:",
        image_count
    )

    print(
        "Locations checked:",
        len(features)
    )

# --------------------------------------------------
# 6. SAVE DIAGNOSTIC RESULTS
# --------------------------------------------------

diagnostic = pd.DataFrame(results)

diagnostic["valid_image_count"] = (
    diagnostic["valid_image_count"].fillna(0)
)

output_dir = "reports"
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(
    output_dir,
    "gee_diagnostic_42_locations_2025.csv"
)

diagnostic.to_csv(
    output_path,
    index=False
)

# --------------------------------------------------
# 7. DISPLAY SUMMARY
# --------------------------------------------------

print("\n========== FINAL DIAGNOSTIC ==========")

for period in range(11):

    subset = diagnostic[
        diagnostic["period"] == period
    ]

    valid_locations = (
        subset["NDVI"].notna().sum()
    )

    locations_with_observations = (
        subset["valid_image_count"] > 0
    ).sum()

    print(
        f"Period {period}: "
        f"Valid NDVI locations = "
        f"{valid_locations}/42 | "
        f"Locations with valid observations = "
        f"{locations_with_observations}/42"
    )

print("\nDiagnostic saved successfully:")
print(output_path)

print("\nNo original dataset or cache files were modified.")
