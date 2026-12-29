import pandas as pd

df = pd.read_csv('data/combined_historical_data.csv')

print("Combined historical dataset loaded successfully!")

print("\nDataset shape:", df.shape)

print("\nComplete dataset:")
print(df)

print("\nRecords per year:")
print(df.groupby('Year').size())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate years:")
print(df.duplicated(['Year']).sum())

print("\nNDVI range:")
print(df['Average_NDVI'].min(), "to", df['Average_NDVI'].max())

print("\nRainfall range:")
print(df['Rainfall_mm'].min(), "to", df['Rainfall_mm'].max())

print("\nLST range:")
print(
    df['Average_LST_Celsius'].min(),
    "to",
    df['Average_LST_Celsius'].max()
)

print("\nValid NDVI months:")
print(df[['Year', 'Valid_NDVI_Months']])

print("\nTotal records:", len(df))