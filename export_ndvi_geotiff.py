
import ee
import geemap
import json
import os

# 1. Connect to Google Earth Engine
ee.Initialize(project="farmer-first-517106")

print("Google Earth Engine connected successfully!")

# 2. Set project paths
project_dir = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

boundary_path = os.path.join(
    project_dir,
    "data",
    "aspari_mandal_boundary.geojson"
)

output_path = os.path.join(
    project_dir,
    "data",
    "ndvi_aspari_2025.tif"
)

# 3. Load Aspari Mandal boundary
with open(boundary_path, "r") as file:
    geojson_data = json.load(file)

boundary = ee.Geometry(
    geojson_data["features"][0]["geometry"]
)

print("Aspari boundary loaded successfully!")

# 4. Load Sentinel-2 imagery
sentinel = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(boundary)
    .filterDate("2025-06-01", "2025-11-01")
)

image_count = sentinel.size().getInfo()

print("Sentinel-2 images:", image_count)

if image_count == 0:
    raise ValueError("No Sentinel-2 images found!")

# 5. Cloud masking and NDVI calculation
def calculate_ndvi(image):

    scl = image.select("SCL")

    mask = (
        scl.neq(3)
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )

    ndvi = image.normalizedDifference(
        ["B8", "B4"]
    ).rename("NDVI")

    return (
        ndvi.updateMask(mask)
        .copyProperties(image, ["system:time_start"])
    )

# 6. Create seasonal NDVI composite
ndvi_collection = sentinel.map(calculate_ndvi)

ndvi_image = (
    ndvi_collection
    .median()
    .clip(boundary)
    .toFloat()
)

print("NDVI composite created successfully!")

# 7. Export GeoTIFF
try:

    print("Starting NDVI GeoTIFF download...")

    geemap.ee_export_image(
        ndvi_image,
        filename=output_path,
        scale=20,
        region=boundary,
        file_per_band=False
    )

    # 8. Verify downloaded file
    if (
        os.path.exists(output_path)
        and os.path.getsize(output_path) > 0
    ):

        print("\nNDVI GeoTIFF downloaded successfully!")
        print("File:", output_path)
        print(
            "File size:",
            round(os.path.getsize(output_path) / (1024 * 1024), 2),
            "MB"
        )

    else:
        raise RuntimeError(
            "GeoTIFF download failed or produced an empty file."
        )

except Exception as error:

    print("\nNDVI EXPORT FAILED!")
    print("Error:", error)
