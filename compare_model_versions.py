
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

df = pd.read_csv("data/model_dataset.csv")

# Chronological split
train = df[df["split"].isin(["train", "test"])].copy()
test = df[df["split"] == "extra"].copy()

target = "target_NDVI"

feature_sets = {
    "NDVI only": ["NDVI"],
    "NDVI + NDWI": ["NDVI", "NDWI"],
    "All features": [
        "NDVI",
        "NDWI",
        "rain_anomaly_mm",
        "lst_anomaly_c",
        "s2_image_count"
    ]
}

def create_model():
    return Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        ),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=300,
                max_depth=15,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1
            )
        )
    ])

results = []

y_test = test[target].values

# Persistence baseline
baseline = test["NDVI"].values

results.append({
    "Model": "Persistence baseline",
    "MAE": mean_absolute_error(y_test, baseline),
    "RMSE": np.sqrt(mean_squared_error(y_test, baseline)),
    "R2": r2_score(y_test, baseline)
})

# Test different feature sets
for name, features in feature_sets.items():

    model = create_model()

    model.fit(
        train[features],
        train[target]
    )

    predictions = model.predict(test[features])

    results.append({
        "Model": name,
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(
            mean_squared_error(y_test, predictions)
        ),
        "R2": r2_score(y_test, predictions)
    })

# Predict NDVI change instead of future NDVI
train_delta = train["target_NDVI"] - train["NDVI"]

delta_model = create_model()

delta_model.fit(
    train[feature_sets["All features"]],
    train_delta
)

predicted_delta = delta_model.predict(
    test[feature_sets["All features"]]
)

delta_predictions = (
    test["NDVI"].values + predicted_delta
)

results.append({
    "Model": "NDVI change prediction",
    "MAE": mean_absolute_error(y_test, delta_predictions),
    "RMSE": np.sqrt(
        mean_squared_error(y_test, delta_predictions)
    ),
    "R2": r2_score(y_test, delta_predictions)
})

# Display comparison
results_df = pd.DataFrame(results)

print("\n========== 2025 MODEL COMPARISON ==========")

print(
    results_df.sort_values("MAE")
    .round(4)
    .to_string(index=False)
)

print("\nLower MAE and RMSE are better.")
print("Higher R2 is better.")
