
import os
import json
import ee
import pandas as pd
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
# 2. LOAD THE 42 MISSING LOCATIONS
# --------------------------------------------------

coordinates = pd.read_csv(
    os.path.join("data", "sample_points_coordinates.csv")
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

print("Locations loaded:", len(missing_points))

# --------------------------------------------------
# 3. LOAD ASPARI BOUNDARY
# --------------------------------------------------

with open(
    os.path.join("data", "aspari_mandal_boundary.geojson"),
    "r"
) as file:
    boundary_data = json.load(file)

if boundary_data["type"] == "FeatureCollection":

    boundary_features = []

    for feature in boundary_data["features"]:

        if feature.get("geometry") is not None:
            boundary_features.append(
                ee.Feature(
                    ee.Geometry(feature["geometry"])
                )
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
# 4. SCL CLASS DEFINITIONS
# --------------------------------------------------

scl_classes = {
    0: "No_Data",
    1: "Saturated_Defective",
    2: "Dark_Area",
    3: "Cloud_Shadow",
    4: "Vegetation",
    5: "Bare_Soil",
    6: "Water",
    7: "Unclassified",
    8: "Medium_Cloud",
    9: "High_Cloud",
    10: "Cirrus",
    11: "Snow_Ice"
}

# --------------------------------------------------
# 5. CHECK ALL 11 PERIODS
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
        .select("SCL")
    )

    image_count = collection.size().getInfo()

    print("Regional Sentinel-2 images:", image_count)

    if image_count == 0:

        for point_id in missing_ids:

            record = {
                "point_id": point_id,
                "period": period,
                "start_date": str(period_start),
                "end_date": str(period_end),
                "sentinel_image_count": 0,
                "SCL_coverage_count": 0
            }

            for class_name in scl_classes.values():
                record[class_name] = 0

            results.append(record)

        continue

    # Count valid SCL observations at each pixel
    coverage_count = (
        collection.count()
        .rename("SCL_coverage_count")
    )

    class_images = []

    # Count how many images contain each SCL class
    for class_value, class_name in scl_classes.items():

        band_name = class_name

        class_count = (
            collection.map(
                lambda image: (
                    image.select("SCL")
                    .eq(class_value)
                    .rename(band_name)
                )
            )
            .sum()
            .rename(band_name)
        )

        class_images.append(class_count)

    combined = ee.Image.cat(
        [coverage_count] + class_images
    )

    # SCL is natively 20 metres
    sampled = combined.reduceRegions(
        collection=points,
        reducer=ee.Reducer.first(),
        scale=20,
        tileScale=4
    )

    features = sampled.getInfo()["features"]

    for feature in features:

        properties = feature["properties"]

        record = {
            "point_id": int(properties["point_id"]),
            "period": period,
            "start_date": str(period_start),
            "end_date": str(period_end),
            "sentinel_image_count": image_count,
            "SCL_coverage_count": (
                properties.get("SCL_coverage_count") or 0
            )
        }

        for class_name in scl_classes.values():

            record[class_name] = (
                properties.get(class_name) or 0
            )

        results.append(record)

    print("Locations checked:", len(features))

# --------------------------------------------------
# 6. SAVE RESULTS
# --------------------------------------------------

diagnostic = pd.DataFrame(results)

output_dir = "reports"
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(
    output_dir,
    "scl_diagnostic_42_locations_2025.csv"
)

diagnostic.to_csv(
    output_path,
    index=False
)

print("\n========== SCL DIAGNOSTIC SUMMARY ==========")

for period in range(11):

    subset = diagnostic[
        diagnostic["period"] == period
    ]

    print(f"\nPeriod {period}")

    print(
        "Locations with SCL coverage:",
        (subset["SCL_coverage_count"] > 0).sum(),
        "/42"
    )

    for class_name in scl_classes.values():

        total = subset[class_name].sum()

        if total > 0:
            print(f"{class_name}: {int(total)}")

print("\nDiagnostic saved successfully:")
print(output_path)

print("\nOriginal datasets and cache files were not modified.")
