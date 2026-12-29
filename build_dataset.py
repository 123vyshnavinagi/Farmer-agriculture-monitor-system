import json
import os
import time
from datetime import date, timedelta

import ee
import pandas as pd

# Work from the project folder (the parent of scripts/)
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Connect to Google Earth Engine
ee.Initialize(project="farmer-first-517106")

POINTS = 300
YEARS = range(2019, 2026)
PERIODS = 11

# Load Aspari Mandal boundary
with open("data/aspari_mandal_boundary.geojson") as f:
    boundary = json.load(f)

geometry = ee.Geometry(boundary["features"][0]["geometry"])

# Sample cropland points using ESA WorldCover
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


points = ee.FeatureCollection([
    ee.Feature(
        ee.Geometry.Point(p["geometry"]["coordinates"]),
        {"point_id": i}
    )
    for i, p in enumerate(sampled)
])


print("Sample points:", len(sampled))

if not sampled:
    raise SystemExit("No cropland points found. Check the boundary file.")

# Satellite collections
s2 = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(geometry)
)

chirps = (
    ee.ImageCollection("UCSB-CHC/CHIRPS/V3/DAILY_RNL")
    .select("precipitation")
)

modis = ee.ImageCollection("MODIS/061/MOD11A2")


def empty(names):
    return (
        ee.Image.constant([0] * len(names))
        .rename(names)
        .toFloat()
        .updateMask(0)
    )


# Sentinel-2 vegetation indices
def indices(image):
    scl = image.select("SCL")

    clear = (
        scl.neq(0)
        .And(scl.neq(1))
        .And(scl.neq(3))
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )

    ndvi = image.normalizedDifference(
        ["B8", "B4"]
    ).rename("NDVI")

    ndwi = image.normalizedDifference(
        ["B8", "B11"]
    ).rename("NDWI")

    return (
        ndvi.addBands(ndwi)
        .updateMask(clear)
        .toFloat()
    )


# MODIS temperature in Celsius
def celsius(image):
    usable = image.select("QC_Day").bitwiseAnd(3).lte(1)

    return (
        image.select("LST_Day_1km")
        .multiply(0.02)
        .subtract(273.15)
        .updateMask(usable)
        .rename("LST")
        .toFloat()
    )


# 30-day rainfall
def rain_30d(end):
    return chirps.filterDate(
        end.advance(-30, "day"),
        end
    ).sum()


def lst_mean(start, end):
    images = modis.filterDate(start, end).map(celsius)

    return (
        images.merge(
            ee.ImageCollection([empty(["LST"])])
        ).mean()
    )


def features(year, period):

    first = date(year, 6, 1) + timedelta(days=14 * period)
    last = min(
        first + timedelta(days=14),
        date(year, 11, 1)
    )

    start = ee.Date(first.isoformat())
    end = ee.Date(last.isoformat())

    # Sentinel-2 composite
    optical_collection = (
        s2.filterDate(start, end)
        .map(indices)
    )

    image_count = optical_collection.size()

    optical = (
        optical_collection
        .merge(
            ee.ImageCollection([
                empty(["NDVI", "NDWI"])
            ])
        )
        .median()
    )

    # Historical rainfall normal
    def shifted_date(y):
        return end.advance(
            ee.Number(y).subtract(year),
            "year"
        )

    rain_normal = ee.ImageCollection(
        ee.List.sequence(1991, 2020).map(
            lambda y: rain_30d(shifted_date(y))
        )
    ).mean()

    rain_anomaly = (
        rain_30d(end)
        .subtract(rain_normal)
        .rename("rain_anomaly_mm")
    )

    # Historical temperature normal
    def shifted_start(y):
        return start.advance(
            ee.Number(y).subtract(year),
            "year"
        )

    def shifted_end(y):
        return end.advance(
            ee.Number(y).subtract(year),
            "year"
        )

    lst_normal = ee.ImageCollection(
        ee.List.sequence(2001, 2020).map(
            lambda y: lst_mean(
                shifted_start(y),
                shifted_end(y)
            )
        )
    ).mean()

    lst_anomaly = (
        lst_mean(start, end)
        .subtract(lst_normal)
        .rename("lst_anomaly_c")
    )

    combined = (
        optical
        .addBands(rain_anomaly.toFloat())
        .addBands(lst_anomaly)
        .addBands(
            ee.Image.constant(image_count)
            .rename("s2_image_count")
            .toFloat()
        )
    )

    result = combined.reduceRegions(
        collection=points,
        reducer=ee.Reducer.first(),
        scale=10
    ).getInfo()

    output = []

    for feature in result["features"]:
        output.append({
            **feature["properties"],
            "year": year,
            "period": period,
            "start_date": first.isoformat(),
            "end_date": last.isoformat()
        })

    return output


# Build complete dataset. Each finished period is saved, so a rerun
# continues where it stopped. Delete data/cache if you change this script.
os.makedirs("data/cache", exist_ok=True)


def features_with_retry(year, period, attempts=3):
    path = f"data/cache/{year}_{period:02d}.json"

    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)

    for attempt in range(1, attempts + 1):
        try:
            result = features(year, period)
            break
        except Exception as error:
            print(f"Attempt {attempt} failed: {error}")
            if attempt == attempts:
                raise
            time.sleep(30 * attempt)

    with open(path, "w") as f:
        json.dump(result, f)

    return result


rows = []

for year in YEARS:
    for period in range(PERIODS):

        rows.extend(features_with_retry(year, period))

        print(
            f"{year}: period "
            f"{period + 1}/{PERIODS} completed"
        )


df = pd.DataFrame(rows)

# Ensure consistent columns
columns = [
    "point_id",
    "year",
    "period",
    "start_date",
    "end_date",
    "NDVI",
    "NDWI",
    "rain_anomaly_mm",
    "lst_anomaly_c",
    "s2_image_count"
]

df = df.reindex(columns=columns)

df = df.sort_values(
    ["point_id", "year", "period"]
).reset_index(drop=True)

# Calculate changes and next-period NDVI
season = df.groupby(["point_id", "year"])

df["NDWI_change"] = season["NDWI"].diff()
# Assign NDVI from exactly the next consecutive period
next_period_data = df[
    ["point_id", "year", "period", "NDVI"]
].copy()

next_period_data["period"] -= 1

next_period_data = next_period_data.rename(
    columns={"NDVI": "target_NDVI"}
)

df = df.merge(
    next_period_data,
    on=["point_id", "year", "period"],
    how="left"
)


# Chronological split
df["split"] = df["year"].map(
    lambda y:
    "train" if y <= 2022
    else "test" if y in (2023, 2024)
    else "extra"
)

# Keep rows with valid NDVI and target
df = df.dropna(
    subset=["NDVI", "target_NDVI"]
).copy()

# Save modelling dataset
df.to_csv(
    "data/model_dataset.csv",
    index=False
)

print("\nDATASET CREATED")
print("Total rows:", len(df))

print("\nRows by year and split:")
print(df.groupby(["year", "split"]).size())

print("\nMissing values:")
print(df.isnull().sum())

print("\nSentinel-2 image count:")
print(df["s2_image_count"].describe())