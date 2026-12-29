
import pandas as pd
import matplotlib.pyplot as plt

# Load updated drought assessment
df = pd.read_csv(
    'data/drought_risk_assessment_complete_ndvi.csv'
)

print("Drought assessment loaded successfully!")
print(df.head())

print("\nAvailable columns:")
print(df.columns.tolist())


# Annual Drought Indicator Score

plt.figure(figsize=(10, 5))

plt.bar(
    df['Year'].astype(str),
    df['Drought_Indicator_Score']
)

plt.title('Annual Drought Indicator Score (2019–2025)')
plt.xlabel('Year')
plt.ylabel('Drought Indicator Score (0–3)')

plt.ylim(0, 3.5)
plt.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()

plt.savefig('data/annual_drought_indicator_score.png')

plt.show()

print("Drought indicator graph saved successfully!")


# Annual Drought Indicator Score

plt.figure(figsize=(10, 5))

plt.bar(
    df['Year'].astype(str),
    df['Drought_Indicator_Score']
)

plt.title('Annual Drought Indicator Score (2019–2025)')
plt.xlabel('Year')
plt.ylabel('Drought Indicator Score (0–3)')

plt.ylim(0, 3.5)
plt.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()

plt.savefig('data/annual_drought_indicator_score.png')

plt.show()

print("Drought indicator graph saved successfully!")


# Drought Warning Category Distribution

category_counts = df['Drought_Risk_Category'].value_counts()

plt.figure(figsize=(9, 5))

plt.bar(
    category_counts.index,
    category_counts.values
)

plt.title('Drought Warning Category Distribution (2019–2025)')
plt.xlabel('Drought Warning Category')
plt.ylabel('Number of Years')

plt.xticks(rotation=20, ha='right')
plt.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()

plt.savefig('data/drought_warning_category_distribution.png')

plt.show()

print("Drought warning category graph saved successfully!")
print(category_counts)


# Environmental Anomaly Comparison

plt.figure(figsize=(11, 6))

plt.plot(
    df['Year'], df['NDVI_Anomaly'],
    marker='o', label='NDVI Anomaly (%)'
)

plt.plot(
    df['Year'], df['Rainfall_Anomaly'],
    marker='s', label='Rainfall Anomaly (%)'
)

plt.plot(
    df['Year'], df['LST_Anomaly'],
    marker='^', label='LST Anomaly (%)'
)

plt.axhline(y=0, linestyle='--', alpha=0.7)

plt.title('Environmental Anomaly Comparison (2019–2025)')
plt.xlabel('Year')
plt.ylabel('Anomaly (%)')

plt.xticks(df['Year'])
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()

plt.savefig('data/environmental_anomaly_comparison.png')

plt.show()

print("Environmental anomaly comparison graph saved successfully!")
