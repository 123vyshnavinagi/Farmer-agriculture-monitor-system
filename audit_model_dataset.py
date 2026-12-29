import pandas as pd

df = pd.read_csv("data/model_dataset.csv")

print("========== MODEL DATASET AUDIT ==========")

print("\nDataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nUnique locations:")
print(df["point_id"].nunique())

print("\nDuplicate location-period records:")
print(df.duplicated(["point_id", "year", "period"]).sum())

print("\nMissing values:")
print(df.isnull().sum())

print("\nPeriod distribution:")
print(df["period"].value_counts().sort_index())

print("\nRecords per location:")
print(df.groupby("point_id").size().describe())

print("\n========== AUDIT COMPLETE ==========")

print("\n========== MISSING FEATURE ANALYSIS ==========")

features = ["lst_anomaly_c", "NDWI_change"]

for feature in features:
    print(f"\nFeature: {feature}")

    print("Missing values by split:")
    print(
        df.groupby("split")[feature]
        .apply(lambda x: x.isnull().sum())
    )

    print("\nMissing values by period:")
    print(
        df.groupby("period")[feature]
        .apply(lambda x: x.isnull().sum())
    )

print("\n========== SPLIT DISTRIBUTION ==========")
print(df["split"].value_counts())

print("\n========== YEAR DISTRIBUTION ==========")
print(df["year"].value_counts().sort_index())