import pandas as pd

# Load integrated historical dataset
df = pd.read_csv('data/combined_historical_data.csv')

print("Historical environmental dataset loaded successfully!")

print("\nHistorical Data:")
print(df)

print("\nHistorical averages:")
print("Average NDVI:", df['Average_NDVI'].mean())
print("Average Rainfall:", df['Rainfall_mm'].mean(), "mm")
print("Average LST:", df['Average_LST_Celsius'].mean(), "°C")
# Calculate environmental anomalies (%)

df['NDVI_Anomaly'] = (
    (df['Average_NDVI'] - df['Average_NDVI'].mean())
    / df['Average_NDVI'].mean()
) * 100

df['Rainfall_Anomaly'] = (
    (df['Rainfall_mm'] - df['Rainfall_mm'].mean())
    / df['Rainfall_mm'].mean()
) * 100

df['LST_Anomaly'] = (
    (df['Average_LST_Celsius'] - df['Average_LST_Celsius'].mean())
    / df['Average_LST_Celsius'].mean()
) * 100

print("\nEnvironmental Anomaly Analysis:")

print(df[
    ['Year', 'NDVI_Anomaly', 'Rainfall_Anomaly', 'LST_Anomaly']
].round(2))

# Save environmental anomaly results

df.to_csv(
    'data/environmental_anomalies.csv',
    index=False
)

print("\nEnvironmental anomaly dataset saved successfully!")

# Preliminary drought indicator conditions

df['Low_Rainfall'] = df['Rainfall_Anomaly'] <= -20

df['Low_Vegetation'] = df['NDVI_Anomaly'] <= -10

df['High_Temperature'] = df['LST_Anomaly'] >= 5

print("\nPreliminary Drought Indicators:")

print(df[
    ['Year', 'Low_Rainfall', 'Low_Vegetation', 'High_Temperature']
])

# Calculate preliminary drought indicator score

df['Drought_Indicator_Score'] = (
    df['Low_Rainfall'].astype(int)
    + df['Low_Vegetation'].astype(int)
    + df['High_Temperature'].astype(int)
)

print("\nDrought Indicator Scores:")

print(df[
    ['Year', 'Drought_Indicator_Score']
])

# Assign preliminary drought warning categories

def classify_drought(score):

    if score == 0:
        return "No Warning Signals"

    elif score == 1:
        return "Low Warning"

    elif score == 2:
        return "Moderate Warning"

    else:
        return "High Warning"


df['Drought_Risk_Category'] = (
    df['Drought_Indicator_Score'].apply(classify_drought)
)

print("\nPreliminary Drought Risk Assessment:")

print(df[
    ['Year', 'Drought_Indicator_Score', 'Drought_Risk_Category']
])

# Save preliminary drought assessment

df.to_csv(
    'data/drought_risk_assessment.csv',
    index=False
)

print("\nDrought risk assessment saved successfully!")

# Check NDVI data coverage

print("\nNDVI Data Coverage:")

print(df[
    ['Year', 'Valid_NDVI_Months']
])

print("\nYears with incomplete NDVI coverage:")

print(
    df[df['Valid_NDVI_Months'] < 5][
        ['Year', 'Valid_NDVI_Months']
    ]
)

# Sensitivity analysis: exclude incomplete NDVI year

df_complete = df[df['Valid_NDVI_Months'] == 5].copy()

# Calculate reference averages using 2019-2025
ndvi_baseline = df_complete['Average_NDVI'].mean()
rainfall_baseline = df_complete['Rainfall_mm'].mean()
lst_baseline = df_complete['Average_LST_Celsius'].mean()

# Recalculate anomalies
df_complete['NDVI_Anomaly'] = (
    (df_complete['Average_NDVI'] - ndvi_baseline)
    / ndvi_baseline
) * 100

df_complete['Rainfall_Anomaly'] = (
    (df_complete['Rainfall_mm'] - rainfall_baseline)
    / rainfall_baseline
) * 100

df_complete['LST_Anomaly'] = (
    (df_complete['Average_LST_Celsius'] - lst_baseline)
    / lst_baseline
) * 100

print("\nSensitivity Analysis (2019-2025):")

print(df_complete[
    ['Year', 'NDVI_Anomaly', 'Rainfall_Anomaly', 'LST_Anomaly']
].round(2))

# Recalculate drought indicators using complete NDVI years

df_complete['Low_Rainfall'] = (
    df_complete['Rainfall_Anomaly'] <= -20
)

df_complete['Low_Vegetation'] = (
    df_complete['NDVI_Anomaly'] <= -10
)

df_complete['High_Temperature'] = (
    df_complete['LST_Anomaly'] >= 5
)

# Calculate new indicator score

df_complete['Drought_Indicator_Score'] = (
    df_complete['Low_Rainfall'].astype(int)
    + df_complete['Low_Vegetation'].astype(int)
    + df_complete['High_Temperature'].astype(int)
)

print("\nUpdated Drought Indicator Assessment (2019-2025):")

print(df_complete[
    ['Year', 'Low_Rainfall',
     'Low_Vegetation', 'High_Temperature',
     'Drought_Indicator_Score']
])

# Assign updated drought warning categories

def classify_drought(score):

    if score == 0:
        return "No Warning Signals"
    elif score == 1:
        return "Low Warning"
    elif score == 2:
        return "Moderate Warning"
    else:
        return "High Warning"


df_complete['Drought_Risk_Category'] = (
    df_complete['Drought_Indicator_Score'].apply(classify_drought)
)

# Save updated assessment
df_complete.to_csv(
    'data/drought_risk_assessment_complete_ndvi.csv',
    index=False
)

print("\nUpdated Drought Assessment:")

print(df_complete[
    ['Year', 'Drought_Indicator_Score', 'Drought_Risk_Category']
])

print("\nUpdated drought assessment saved successfully!")