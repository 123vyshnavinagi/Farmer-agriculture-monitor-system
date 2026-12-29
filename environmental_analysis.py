import pandas as pd

# Load integrated historical dataset
df = pd.read_csv('data/combined_historical_data.csv')

print("Environmental dataset loaded successfully!")

print("\nDataset:")
print(df)

print("\nDataset information:")
print(df.info())

print("\nStatistical summary:")
print(df.describe())

# Select environmental indicators
indicators = df[
    ['Average_NDVI', 'Rainfall_mm', 'Average_LST_Celsius']
]

# Calculate correlation
correlation = indicators.corr()

print("\nEnvironmental Correlation Matrix:")
print(correlation)