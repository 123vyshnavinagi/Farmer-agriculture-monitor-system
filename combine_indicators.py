
import pandas as pd

# Read the three CSV files
ndvi = pd.read_csv('data/ndvi_comparison.csv')
rainfall = pd.read_csv('data/rainfall_anomaly_comparison.csv')
lst = pd.read_csv('data/lst_comparison.csv')

# Combine all indicators using Year
combined = ndvi.merge(rainfall, on='Year')
combined = combined.merge(lst, on='Year')

# Save the combined dataset
combined.to_csv('data/combined_environmental_data.csv', index=False)

# Display the final results
print("\nCombined Environmental Data:")
print(combined)

print("\nCombined dataset saved successfully!")

print("\nDataset columns:")
print(combined.columns.tolist())

print("\nDataset information:")
print(combined.info())