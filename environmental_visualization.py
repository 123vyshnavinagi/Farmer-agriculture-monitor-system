import pandas as pd
import matplotlib.pyplot as plt

# Load integrated historical dataset
df = pd.read_csv('data/combined_historical_data.csv')

# Annual NDVI trend
plt.figure(figsize=(10, 5))

plt.plot(
    df['Year'],
    df['Average_NDVI'],
    marker='o',
    linewidth=2
)

plt.title('Annual Vegetation Health Trend - Aspari Mandal')
plt.xlabel('Year')
plt.ylabel('Average NDVI')
plt.xticks(df['Year'])
plt.grid(True)

plt.tight_layout()
plt.savefig('data/annual_ndvi_trend.png', dpi=300)

plt.show()

print("Annual NDVI graph created successfully!")

# Annual Rainfall trend
plt.figure(figsize=(10, 5))

plt.plot(
    df['Year'],
    df['Rainfall_mm'],
    marker='o',
    linewidth=2
)

plt.title('Annual Rainfall Trend - Aspari Mandal')
plt.xlabel('Year')
plt.ylabel('Rainfall (mm)')
plt.xticks(df['Year'])
plt.grid(True)

plt.tight_layout()
plt.savefig('data/annual_rainfall_trend.png', dpi=300)

plt.show()

print("Annual Rainfall graph created successfully!")

# Annual Land Surface Temperature trend
plt.figure(figsize=(10, 5))

plt.plot(
    df['Year'],
    df['Average_LST_Celsius'],
    marker='o',
    linewidth=2
)

plt.title('Annual Land Surface Temperature Trend - Aspari Mandal')
plt.xlabel('Year')
plt.ylabel('Land Surface Temperature (°C)')
plt.xticks(df['Year'])
plt.grid(True)

plt.tight_layout()
plt.savefig('data/annual_lst_trend.png', dpi=300)

plt.show()

print("Annual LST graph created successfully!")

# NDVI vs Rainfall
plt.figure(figsize=(8, 5))

plt.scatter(
    df['Rainfall_mm'],
    df['Average_NDVI']
)

plt.title('NDVI vs Rainfall - Aspari Mandal')
plt.xlabel('Rainfall (mm)')
plt.ylabel('Average NDVI')
plt.grid(True)

plt.tight_layout()
plt.savefig('data/ndvi_vs_rainfall.png', dpi=300)

plt.show()

print("NDVI vs Rainfall graph created successfully!")

# NDVI vs Rainfall
plt.figure(figsize=(8, 5))

plt.scatter(
    df['Rainfall_mm'],
    df['Average_NDVI']
)

plt.title('NDVI vs Rainfall - Aspari Mandal')
plt.xlabel('Rainfall (mm)')
plt.ylabel('Average NDVI')
plt.grid(True)

plt.tight_layout()
plt.savefig('data/ndvi_vs_rainfall.png', dpi=300)

plt.show()

print("NDVI vs Rainfall graph created successfully!")

# NDVI vs Land Surface Temperature
plt.figure(figsize=(8, 5))

plt.scatter(
    df['Average_LST_Celsius'],
    df['Average_NDVI']
)

plt.title('NDVI vs Land Surface Temperature - Aspari Mandal')
plt.xlabel('Land Surface Temperature (°C)')
plt.ylabel('Average NDVI')
plt.grid(True)

plt.tight_layout()
plt.savefig('data/ndvi_vs_lst.png', dpi=300)

plt.show()

print("NDVI vs LST graph created successfully!")