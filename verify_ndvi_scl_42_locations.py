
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
# 5. CREATE MATCHED NDVI AND SCL BANDS
# --------------------------------------------------

def create_diagnostic_bands(image):

    scl = image.select("SCL")

    nir = image.select("B8")
    red = image.select("B4")

    # Same NDVI calculation and SCL mask
    mask = (
        scl.neq(0)
        .And(scl.neq(1))
        .And(scl.neq(3))
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )

    ndvi = (
        nir.subtract(red)
        .divide(nir.add(red))
        .rename("NDVI")
        .updateMask(mask)
    )

    # Count whether NDVI is valid in this image
    ndvi_valid = (
        ndvi.mask()
        .unmask(0)
        .rename("NDVI_valid_observations")
    )

    # Count whether SCL has coverage
    scl_coverage = (
        scl.mask()
        .unmask(0)
        .rename("SCL_coverage_observations")
    )

    bands = [
        ndvi_valid,
        scl_coverage
    ]

    # Count each SCL class in the same image
    for class_value, class_name in scl_classes.items():

        class_band = (
            scl.eq(class_value)
            .unmask(0)
            .rename(class_name)
        )

        bands.append(class_band)

    return ee.Image.cat(bands).copyProperties(
        image,
        ["system:time_start"]
    )

# --------------------------------------------------
# 6. CHECK ALL 11 PERIODS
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
    )

    image_count = collection.size().getInfo()

    print("Sentinel-2 images:", image_count)

    if image_count == 0:

        for point_id in missing_ids:

            record = {
                "point_id": point_id,
                "period": period,
                "start_date": str(period_start),
                "end_date": str(period_end),
                "sentinel_image_count": 0,
                "NDVI_valid_observations": 0,
                "SCL_coverage_observations": 0
            }

            for class_name in scl_classes.values():
                record[class_name] = 0

            results.append(record)

        continue

    # Create matching diagnostic bands
    diagnostic_collection = collection.map(
        create_diagnostic_bands
    )

    # Sum observations across the period
    period_image = diagnostic_collection.sum()

    # Sample at the original NDVI extraction scale
    sampled = period_image.reduceRegions(
        collection=points,
        reducer=ee.Reducer.first(),
        scale=10,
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
            "NDVI_valid_observations": (
                properties.get("NDVI_valid_observations") or 0
            ),
            "SCL_coverage_observations": (
                properties.get("SCL_coverage_observations") or 0
            )
        }

        for class_name in scl_classes.values():

            record[class_name] = (
                properties.get(class_name) or 0
            )

        results.append(record)

    print("Locations checked:", len(features))

# --------------------------------------------------
# 7. SAVE DIAGNOSTIC CSV
# --------------------------------------------------

diagnostic = pd.DataFrame(results)

output_dir = "reports"
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(
    output_dir,
    "matched_ndvi_scl_diagnostic_42_2025.csv"
)

diagnostic.to_csv(
    output_path,
    index=False
)

# --------------------------------------------------
# 8. DISPLAY SUMMARY
# --------------------------------------------------

print("\n========== MATCHED NDVI-SCL SUMMARY ==========")

for period in range(11):

    subset = diagnostic[
        diagnostic["period"] == period
    ]

    valid_ndvi = (
        subset["NDVI_valid_observations"] > 0
    ).sum()

    valid_scl = (
        subset["SCL_coverage_observations"] > 0
    ).sum()

    print(f"\nPeriod {period}")

    print(
        "Locations with valid NDVI:",
        valid_ndvi,
        "/42"
    )

    print(
        "Locations with SCL coverage:",
        valid_scl,
        "/42"
    )

    print(
        "Total valid NDVI observations:",
        int(subset["NDVI_valid_observations"].sum())
    )

    print(
        "Total SCL coverage observations:",
        int(subset["SCL_coverage_observations"].sum())
    )

print("\nDiagnostic saved:")
print(output_path)

print("\nOriginal datasets and cache files were not modified.")

