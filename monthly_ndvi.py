
import ee
import pandas as pd
import json

# Connect to Google Earth Engine
ee.Initialize(project='farmer-first-517106')

print("Google Earth Engine connected successfully!")

# Load Aspari Mandal boundary
with open('data/aspari_mandal_boundary.geojson', 'r') as file:
    aspari_data = json.load(file)

aspari_geometry = ee.Geometry(
    aspari_data['features'][0]['geometry']
)

print("Aspari boundary loaded successfully!")


# Load Sentinel-2 satellite dataset
sentinel = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')

# Function to calculate cloud-masked NDVI
def calculate_ndvi(image):

    scl = image.select('SCL')

    cloud_mask = (
        scl.neq(3)
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )

    ndvi = (
        image.normalizedDifference(['B8', 'B4'])
        .rename('NDVI')
        .updateMask(cloud_mask)
    )

    return ndvi

print("Sentinel-2 dataset loaded successfully!")
# Calculate total pixels in Aspari at 100 m scale
total_pixels = ee.Image.constant(1).reduceRegion(
    reducer=ee.Reducer.count(),
    geometry=aspari_geometry,
    scale=100,
    maxPixels=1e9
).get('constant').getInfo()

print("Total Aspari pixels:", total_pixels)

# Function to calculate monthly average NDVI

# Function to calculate monthly NDVI and coverage
def get_monthly_ndvi(year, month):

    start_date = f'{year}-{month:02d}-01'

    if month == 12:
        end_date = f'{year + 1}-01-01'
    else:
        end_date = f'{year}-{month + 1:02d}-01'

    monthly_images = (
        sentinel
        .filterBounds(aspari_geometry)
        .filterDate(start_date, end_date)
        .map(calculate_ndvi)
    )

    image_count = monthly_images.size().getInfo()

    if image_count == 0:
        return None

    monthly_mean = monthly_images.mean()

    # Calculate average NDVI
    ndvi_value = monthly_mean.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=aspari_geometry,
        scale=100,
        maxPixels=1e9
    ).get('NDVI').getInfo()

    # Count valid NDVI pixels
    valid_pixels = monthly_mean.reduceRegion(
        reducer=ee.Reducer.count(),
        geometry=aspari_geometry,
        scale=100,
        maxPixels=1e9
    ).get('NDVI').getInfo()

    if ndvi_value is None or valid_pixels is None:
        return {
            'Year': year,
            'Month': month,
            'Image_Count': image_count,
            'Average_NDVI': None,
            'Valid_Pixels': 0,
            'Coverage_Percent': 0
        }

    coverage_percent = (valid_pixels / total_pixels) * 100
    return {
        'Year': year,
        'Month': month,
        'Image_Count': image_count,
        'Average_NDVI': ndvi_value,
        'Valid_Pixels': valid_pixels,
        'Coverage_Percent': round(coverage_percent, 2)
    }


print("Monthly NDVI function created successfully!")



# Calculate monthly NDVI for 2023 and 2024
results = []

for year in [2023, 2024]:
    for month in range(6, 11):

        result = get_monthly_ndvi(year, month)

        if result is not None:
            results.append(result)

            print(
                f"{year}-{month:02d}: "
                f"NDVI = {result['Average_NDVI']}, "
                f"Images = {result['Image_Count']}, "
                f"Coverage = {result['Coverage_Percent']}%"
            )
        else:
            print(f"{year}-{month:02d}: No images found")

print("\nMonthly NDVI analysis completed!")


# Convert monthly results into a DataFrame
monthly_df = pd.DataFrame(results)

# Save monthly NDVI results
monthly_df.to_csv(
    'data/monthly_ndvi_comparison.csv',
    index=False
)

print("\nMonthly NDVI results saved successfully!")
print(monthly_df)

# Investigate July 2023 satellite availability

july_all = (
    sentinel
    .filterBounds(aspari_geometry)
    .filterDate('2023-07-01', '2023-08-01')
)

july_filtered = july_all.filter(
    ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 30)
)

print("\nJuly 2023 investigation:")
print("Total available images:", july_all.size().getInfo())
print("Images below 30% cloud cover:", july_filtered.size().getInfo())

print(
    "Cloud percentages:",
    july_all.aggregate_array('CLOUDY_PIXEL_PERCENTAGE').getInfo()
)


# Test July 2023 with relaxed scene cloud filter

july_test = (
    sentinel
    .filterBounds(aspari_geometry)
    .filterDate('2023-07-01', '2023-08-01')
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 80))
    .map(calculate_ndvi)
)

print(
    "\nJuly 2023 images with relaxed filter:",
    july_test.size().getInfo()
)

july_ndvi = july_test.mean()

july_value = july_ndvi.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=aspari_geometry,
    scale=100,
    maxPixels=1e9
).get('NDVI').getInfo()

print("July 2023 relaxed-filter NDVI:", july_value)

# Check valid NDVI pixel count for July 2023

valid_pixels = july_ndvi.reduceRegion(
    reducer=ee.Reducer.count(),
    geometry=aspari_geometry,
    scale=100,
    maxPixels=1e9
).get('NDVI').getInfo()

print("July 2023 valid NDVI pixels:", valid_pixels)

