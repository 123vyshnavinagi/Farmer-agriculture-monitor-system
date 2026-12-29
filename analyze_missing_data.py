import pandas as pd

df = pd.read_csv("data/model_dataset.csv")

print("\n========== MISSING VALUES BY YEAR ==========")

for column in ["lst_anomaly_c", "NDWI_change"]:

    print(f"\n{column}")

    print(
        df.groupby("year")[column]
        .apply(lambda x: x.isna().sum())
    )

print("\n========== MISSING PERCENTAGE ==========")

print(
    df[["lst_anomaly_c", "NDWI_change"]]
    .isna()
    .mean()
    .mul(100)
    .round(2)
)

print("\n========== MISSING VALUES BY PERIOD ==========")

for column in ["lst_anomaly_c", "NDWI_change"]:

    print(f"\n{column}")

    print(
        df.groupby("period")[column]
        .apply(lambda x: x.isna().sum())
    )

print("\n========== FEATURE CORRELATIONS ==========")

print(
    df[
        [
            "NDVI",
            "NDWI",
            "rain_anomaly_mm",
            "lst_anomaly_c",
            "NDWI_change",
            "target_NDVI"
        ]
    ].corr().round(3)
)