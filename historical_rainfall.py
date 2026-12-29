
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

# Load CHIRPS rainfall dataset
chirps = ee.ImageCollection(
    'UCSB-CHC/CHIRPS/V3/DAILY_RNL'
)

print("CHIRPS dataset loaded successfully!")

results = []

# Extract monthly rainfall: June–October, 2019–2025
for year in range(2019, 2026):

    for month in range(6, 11):

        start_date = ee.Date.fromYMD(year, month, 1)
        end_date = start_date.advance(1, 'month')

        monthly_rainfall = (
            chirps
            .filterDate(start_date, end_date)
            .select('precipitation')
            .sum()
        )

        rainfall_value = monthly_rainfall.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=boundary.geometry(),
            scale=5500,
            maxPixels=1e13
        ).get('precipitation').getInfo()

        results.append({
            'Year': year,
            'Month': month,
            'Rainfall_mm': rainfall_value
        })

        print(
            f"{year}-{month:02d}: "
            f"Rainfall = {rainfall_value} mm"
        )

# Save monthly rainfall data
rainfall_df = pd.DataFrame(results)

rainfall_df.to_csv(
    'data/historical_monthly_rainfall.csv',
    index=False
)

print("\nMonthly rainfall dataset saved successfully!")
print(rainfall_df)
