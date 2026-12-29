
import pandas as pd

# Load the three historical datasets
ndvi_df = pd.read_csv('data/historical_monthly_ndvi.csv')
rainfall_df = pd.read_csv('data/historical_rainfall.csv')
lst_df = pd.read_csv('data/historical_lst.csv')

print("All three datasets loaded successfully!")

# Calculate annual average NDVI
annual_ndvi = ndvi_df.groupby('Year').agg(
    Average_NDVI=('Average_NDVI', 'mean'),
    Valid_NDVI_Months=('Average_NDVI', 'count')
).reset_index()

print("\nAnnual NDVI summary:")
print(annual_ndvi)

# Combine NDVI and rainfall
combined_df = pd.merge(
    annual_ndvi,
    rainfall_df,
    on='Year',
    how='inner'
)

# Add LST data
combined_df = pd.merge(
    combined_df,
    lst_df,
    on='Year',
    how='inner'
)

# Rename Image_Count for clarity
combined_df.rename(
    columns={'Image_Count': 'LST_Image_Count'},
    inplace=True
) 
# Save integrated dataset
combined_df.to_csv(
    'data/combined_historical_data.csv',
    index=False
)

print("\nCombined historical dataset saved successfully!")

print("\nFinal dataset:")
print(combined_df)

print("\nDataset shape:", combined_df.shape)
print("\nMissing values:")
print(combined_df.isnull().sum())
