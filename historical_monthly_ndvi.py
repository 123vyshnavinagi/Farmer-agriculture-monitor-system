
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

# Load Sentinel-2 dataset
sentinel = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')

print("Sentinel-2 dataset loaded successfully!")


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

print("Cloud-masked NDVI function created successfully!")


# Historical analysis period
years = range(2018, 2026)

# Kharif season: June to October
months = range(6, 11)

print("Historical years:", list(years))
print("Analysis months:", list(months))


# Function to calculate monthly NDVI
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
        return {
            'Year': year,
            'Month': month,
            'Image_Count': 0,
            'Average_NDVI': None,
            'Valid_Pixels': 0
        }

    monthly_mean = monthly_images.mean()


    ndvi_value = monthly_mean.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=aspari_geometry,
        scale=100,
        maxPixels=1e9
    ).get('NDVI').getInfo()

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
            'Valid_Pixels': 0
        }

    return {
        'Year': year,
        'Month': month,
        'Image_Count': image_count,
        'Average_NDVI': ndvi_value,
        'Valid_Pixels': valid_pixels
    }

print("Historical monthly NDVI calculation function created successfully!")


# Calculate historical monthly NDVI
results = []

for year in years:
    for month in months:

        print(f"\nProcessing {year}-{month:02d}...")

        result = get_monthly_ndvi(year, month)

        if result is not None:
            results.append(result)

            print(
                f"NDVI = {result['Average_NDVI']}, "
                f"Images = {result['Image_Count']}, "
                f"Valid Pixels = {result['Valid_Pixels']}"
            )
        else:
            print("No satellite images found.")

print("\nHistorical NDVI analysis completed!")
print("Total monthly records:", len(results))


# Convert historical results into DataFrame
historical_df = pd.DataFrame(results)

# Save historical NDVI dataset
historical_df.to_csv(
    'data/historical_monthly_ndvi.csv',
    index=False
)

print("\nHistorical NDVI dataset saved successfully!")

print("\nDataset preview:")
print(historical_df)

print("\nMissing NDVI values:")
print(historical_df['Average_NDVI'].isna().sum())

print("\nTotal records:", len(historical_df))
