
import ee
import pandas as pd

# Connect to Google Earth Engine
ee.Initialize(project='farmer-first-517106')

print("Google Earth Engine connected successfully!")

# Load Aspari Mandal boundary
with open('data/aspari_mandal_boundary.geojson', 'r') as file:
    aspari_geojson = file.read()

import json
aspari_data = json.loads(aspari_geojson)

# Convert boundary into Earth Engine geometry
aspari_geometry = ee.Geometry(aspari_data['features'][0]['geometry'])

print("Aspari Mandal boundary loaded successfully!")


# Load MODIS Land Surface Temperature dataset
modis = ee.ImageCollection('MODIS/061/MOD11A2')

# Select daytime land surface temperature band
modis_lst = modis.select(['LST_Day_1km', 'QC_Day'])

print("MODIS dataset loaded successfully!")

print("Available bands:", modis_lst.first().bandNames().getInfo())


# Function to process MODIS temperature
def process_lst(image):

    # Select temperature and quality bands
    lst = image.select('LST_Day_1km')
    qc = image.select('QC_Day')

    # Keep only good-quality observations
    good_quality = qc.bitwiseAnd(3).eq(0)

    # Remove invalid temperature values
    valid_lst = lst.gt(0).And(lst.lt(65535))

    # Apply quality mask
    lst = lst.updateMask(good_quality).updateMask(valid_lst)

    # Convert temperature into Celsius
    lst_celsius = lst.multiply(0.02).subtract(273.15)

    return lst_celsius.rename('LST_Celsius')

# Filter MODIS data for Kharif 2023
lst_2023 = (
    modis
    .filterBounds(aspari_geometry)
    .filterDate('2023-06-01', '2023-11-01')
    .map(process_lst)
)

print("Kharif 2023 MODIS images:", lst_2023.size().getInfo())

# Filter MODIS data for Kharif 2024
lst_2024 = (
    modis
    .filterBounds(aspari_geometry)
    .filterDate('2024-06-01', '2024-11-01')
    .map(process_lst)
)

print("Kharif 2024 MODIS images:", lst_2024.size().getInfo())

# Calculate seasonal average LST
mean_lst_2023 = lst_2023.mean()
mean_lst_2024 = lst_2024.mean()

# Calculate average temperature across Aspari Mandal
temperature_2023 = mean_lst_2023.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=aspari_geometry,
    scale=1000,
    maxPixels=1e9
).get('LST_Celsius').getInfo()

temperature_2024 = mean_lst_2024.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=aspari_geometry,
    scale=1000,
    maxPixels=1e9
).get('LST_Celsius').getInfo()

print("Kharif 2023 Average Daytime LST:", temperature_2023, "°C")
print("Kharif 2024 Average Daytime LST:", temperature_2024, "°C")


# Save LST comparison results
lst_results = pd.DataFrame({
    'Year': [2023, 2024],
    'Average_Daytime_LST_Celsius': [
        temperature_2023,
        temperature_2024
    ]
})

lst_results.to_csv('data/lst_comparison.csv', index=False)

print("LST comparison saved successfully!")
