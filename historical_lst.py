
import ee
import pandas as pd
import json

# Connect to Google Earth Engine
ee.Initialize(project='farmer-first-517106')

print("Google Earth Engine connected successfully!")

# Load Aspari boundary
with open('data/aspari_mandal_boundary.geojson', 'r') as file:
    boundary_geojson = json.load(file)

features = []

for feature in boundary_geojson['features']:
    properties = feature.get('properties', {}).copy()
    properties.pop('system:index', None)

    ee_feature = ee.Feature(
        ee.Geometry(feature['geometry']),
        properties
    )

    features.append(ee_feature)

boundary = ee.FeatureCollection(features)

print("Aspari boundary loaded successfully!")

# Load MODIS LST dataset
modis = ee.ImageCollection('MODIS/061/MOD11A2')

print("MODIS LST dataset loaded successfully!")

results = []

# Extract monthly LST: June–October, 2019–2025
for year in range(2019, 2026):

    for month in range(6, 11):

        start_date = ee.Date.fromYMD(year, month, 1)
        end_date = start_date.advance(1, 'month')

        monthly_images = (
            modis
            .filterDate(start_date, end_date)
            .select(['LST_Day_1km', 'QC_Day'])
        )

        # Apply quality mask
        def mask_lst(image):

            lst = image.select('LST_Day_1km')
            qc = image.select('QC_Day')

            good_quality = qc.bitwiseAnd(3).eq(0)

            valid_lst = (
                lst.updateMask(good_quality)
                .updateMask(lst.gt(0))
            )

            lst_celsius = (
                valid_lst.multiply(0.02).subtract(273.15)
            )

            return lst_celsius.copyProperties(
                image, ['system:time_start']
            )

        lst_collection = monthly_images.map(mask_lst)

        image_count = lst_collection.size().getInfo()

                        # Check raw LST pixel coverage before quality masking
        raw_lst = monthly_images.select('LST_Day_1km')

        raw_valid = raw_lst.map(
            lambda image: image.gt(0)
        ).sum().gt(0).selfMask()

        raw_pixel_count = raw_valid.reduceRegion(
            reducer=ee.Reducer.count(),
            geometry=boundary.geometry(),
            scale=1000,
            maxPixels=1e13
        ).get('LST_Day_1km').getInfo()

        print(f"Raw valid pixels: {raw_pixel_count}")

        # Initialize default values
        lst_value = None
        valid_pixels = 0

        if image_count > 0:

            monthly_mean = lst_collection.mean()

            # Calculate average LST
            stats = monthly_mean.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=boundary.geometry(),
                scale=1000,
                maxPixels=1e13
            )

            lst_value = stats.get(
                'LST_Day_1km'
            ).getInfo()

            # Count valid pixels
            pixel_stats = monthly_mean.reduceRegion(
                reducer=ee.Reducer.count(),
                geometry=boundary.geometry(),
                scale=1000,
                maxPixels=1e13
            )

            valid_pixels = pixel_stats.get(
                'LST_Day_1km'
            ).getInfo()

            if valid_pixels is None:
                valid_pixels = 0

        # Store monthly results
        results.append({
            'Year': year,
            'Month': month,
            'Image_Count': image_count,
            'Valid_Pixels': valid_pixels,
            'Average_LST_Celsius': lst_value
        })

        print(
            f"{year}-{month:02d}: "
            f"LST = {lst_value} °C, "
            f"Images = {image_count}, "
            f"Valid Pixels = {valid_pixels}"
        )

# Save monthly LST data
lst_df = pd.DataFrame(results)

lst_df.to_csv(
    'data/historical_monthly_lst.csv',
    index=False
)

print("\nMonthly LST dataset saved successfully!")
print(lst_df)

# Basic validation
print("\nDataset validation:")
print("Total records:", len(lst_df))
print("Missing LST values:", lst_df['Average_LST_Celsius'].isna().sum())
print("Total valid pixels:", lst_df['Valid_Pixels'].sum())
