import pandas as pd

df = pd.read_csv('data/historical_monthly_ndvi.csv')

print("Historical NDVI CSV loaded successfully!")

print("\nDataset shape:", df.shape)

print("\nRecords per year:")
print(df.groupby('Year').size())

print("\nMissing NDVI values:")
print(df['Average_NDVI'].isna().sum())

print("\nDuplicate Year-Month records:")
print(df.duplicated(['Year', 'Month']).sum())

print("\nNDVI range:")
print(df['Average_NDVI'].min(), "to", df['Average_NDVI'].max())

print("\nMissing values by column:")
print(df.isnull().sum())