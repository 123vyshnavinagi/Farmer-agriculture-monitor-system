import pandas as pd

df = pd.read_csv('data/historical_rainfall.csv')

print("Historical rainfall CSV loaded successfully!")

print("\nDataset shape:", df.shape)

print("\nRainfall records:")
print(df)

print("\nRecords per year:")
print(df.groupby('Year').size())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate years:")
print(df.duplicated(['Year']).sum())

print("\nRainfall range:")
print(df['Rainfall_mm'].min(), "to", df['Rainfall_mm'].max())

print("\nTotal records:", len(df))