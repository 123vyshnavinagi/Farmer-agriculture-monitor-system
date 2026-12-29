import ee
import json

# Connect to Google Earth Engine
ee.Initialize(project='farmer-first-517106')

# Load Aspari Mandal boundary
with open('data/aspari_mandal_boundary.geojson', 'r') as file:
    boundary_data = json.load(file)

# Convert boundary into Earth Engine geometry
aspari_geometry = ee.Geometry(boundary_data['features'][0]['geometry'])

# Check the boundary
print("Google Earth Engine connected successfully!")
print("Aspari Mandal boundary loaded!")
print("Area in square kilometers:",
      aspari_geometry.area().divide(1_000_000).getInfo())
      # Load Sentinel-2 satellite images for Kharif 2023
sentinel_collection = (
    ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(aspari_geometry)
    .filterDate('2023-06-01', '2023-11-01')
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 30))
)

# Count available images
image_count = sentinel_collection.size().getInfo()

print("Sentinel-2 images available:", image_count)
# Function to calculate NDVI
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

# Calculate NDVI for all 21 images
ndvi_collection = sentinel_collection.map(calculate_ndvi)

# Create seasonal average NDVI
mean_ndvi = ndvi_collection.mean().clip(aspari_geometry)

# Calculate average NDVI across Aspari Mandal
average_ndvi = mean_ndvi.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=aspari_geometry,
    scale=100,
    maxPixels=1e9
).get('NDVI').getInfo()

print("Average NDVI for Kharif 2023:", average_ndvi)
# Load Sentinel-2 images for Kharif 2024
sentinel_2024 = (
    ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(aspari_geometry)
    .filterDate('2024-06-01', '2024-11-01')
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 30))
)

print("Sentinel-2 images available in 2024:",
      sentinel_2024.size().getInfo())
      # Calculate NDVI for Kharif 2024
ndvi_2024 = sentinel_2024.map(calculate_ndvi)

# Create seasonal average NDVI
mean_ndvi_2024 = ndvi_2024.mean().clip(aspari_geometry)

# Calculate average NDVI across Aspari Mandal
average_ndvi_2024 = mean_ndvi_2024.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=aspari_geometry,
    scale=100,
    maxPixels=1e9
).get('NDVI').getInfo()

print("Average NDVI for Kharif 2024:", average_ndvi_2024)
import pandas as pd

results = pd.DataFrame({
    "Year": [2023, 2024],
    "Image_Count": [21, 7],
    "Average_NDVI": [
        average_ndvi,
        average_ndvi_2024
    ]
})

results.to_csv("data/ndvi_comparison.csv", index=False)

print("NDVI comparison saved successfully!")


# ==========================================
# CHIRPS RAINFALL DATA AVAILABILITY
# ==========================================

chirps = ee.ImageCollection(
    'UCSB-CHC/CHIRPS/V3/DAILY_RNL'
).select('precipitation')

# Kharif 2023
rain_2023 = (
    chirps
    .filterBounds(aspari_geometry)
    .filterDate('2023-06-01', '2023-11-01')
)

# Kharif 2024
rain_2024 = (
    chirps
    .filterBounds(aspari_geometry)
    .filterDate('2024-06-01', '2024-11-01')
)

# Count available daily rainfall images
print("CHIRPS images for 2023:", rain_2023.size().getInfo())
print("CHIRPS images for 2024:", rain_2024.size().getInfo())


# ==========================================
# SEASONAL RAINFALL CALCULATION
# ==========================================

# Sum daily rainfall for each season
total_rain_2023 = rain_2023.sum()
total_rain_2024 = rain_2024.sum()

# Calculate average rainfall across Aspari Mandal
rainfall_2023 = total_rain_2023.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=aspari_geometry,
    scale=5566,
    maxPixels=1e9
).get('precipitation').getInfo()

rainfall_2024 = total_rain_2024.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=aspari_geometry,
    scale=5566,
    maxPixels=1e9
).get('precipitation').getInfo()

print("Total rainfall in Kharif 2023 (mm):", rainfall_2023)
print("Total rainfall in Kharif 2024 (mm):", rainfall_2024)

# Save rainfall comparison

rainfall_results = pd.DataFrame({
    "Year": [2023, 2024],
    "Seasonal_Rainfall_mm": [
        rainfall_2023,
        rainfall_2024
    ]
})

rainfall_results.to_csv(
    "data/rainfall_comparison.csv",
    index=False
)

print("Rainfall comparison saved successfully!")


# ==========================================
# HISTORICAL RAINFALL BASELINE (1991-2020)
# ==========================================

# Generate years from 1991 to 2020
historical_years = ee.List.sequence(1991, 2020)

# Calculate total Kharif rainfall for each year
def get_seasonal_rainfall(year):
    year = ee.Number(year)

    start_date = ee.Date.fromYMD(year, 6, 1)
    end_date = ee.Date.fromYMD(year, 11, 1)

    annual_rainfall = (
        chirps
        .filterDate(start_date, end_date)
        .sum()
        .rename('precipitation')
    )

    return annual_rainfall.set('year', year)

# Create collection of 30 seasonal rainfall images
historical_collection = ee.ImageCollection.fromImages(
    historical_years.map(get_seasonal_rainfall)
)

# Calculate historical average
historical_mean = historical_collection.mean()

# Calculate average across Aspari Mandal
historical_rainfall = historical_mean.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=aspari_geometry,
    scale=5566,
    maxPixels=1e9
).get('precipitation').getInfo()

print("Historical Kharif rainfall average (1991-2020):",
      historical_rainfall, "mm")

# ==========================================
# RAINFALL ANOMALY CALCULATION
# ==========================================

anomaly_2023 = (
    (rainfall_2023 - historical_rainfall)
    / historical_rainfall
) * 100

anomaly_2024 = (
    (rainfall_2024 - historical_rainfall)
    / historical_rainfall
) * 100

print("2023 Rainfall Anomaly (%):", anomaly_2023)
print("2024 Rainfall Anomaly (%):", anomaly_2024)

# Save results
anomaly_results = pd.DataFrame({
    "Year": [2023, 2024],
    "Rainfall_mm": [rainfall_2023, rainfall_2024],
    "Historical_Average_mm": [
        historical_rainfall,
        historical_rainfall
    ],
    "Rainfall_Anomaly_Percent": [
        anomaly_2023,
        anomaly_2024
    ]
})

anomaly_results.to_csv(
    "data/rainfall_anomaly_comparison.csv",
    index=False
)

print("Rainfall anomaly results saved successfully!")
