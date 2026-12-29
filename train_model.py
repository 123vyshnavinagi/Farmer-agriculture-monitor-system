
import os
import joblib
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

# Load dataset
df = pd.read_csv("data/model_dataset.csv")

# Features for the first model
features = [
    "NDVI",
    "NDWI",
    "rain_anomaly_mm",
    "lst_anomaly_c",
    "s2_image_count"
]

target = "target_NDVI"

# Separate training and testing data
train = df[df["split"] == "train"].copy()
test = df[df["split"] == "test"].copy()

X_train = train[features]
y_train = train[target]

X_test = test[features]
y_test = test[target]

print("Training rows:", len(train))
print("Testing rows:", len(test))

# Baseline: next NDVI = current NDVI
baseline_predictions = X_test["NDVI"]

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_predictions)
)

print("\n========== BASELINE RESULTS ==========")
print("Baseline MAE:", round(baseline_mae, 4))
print("Baseline RMSE:", round(baseline_rmse, 4))

# Build preprocessing and model pipeline
model = Pipeline([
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

# Train model
print("\nTraining Random Forest...")

model.fit(X_train, y_train)

# Predict test data
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

print("\n========== RANDOM FOREST RESULTS ==========")
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

# Compare baseline and model
print("\n========== MODEL COMPARISON ==========")

print("Baseline MAE:", round(baseline_mae, 4))
print("Random Forest MAE:", round(mae, 4))

if mae < baseline_mae:
    print("Random Forest performs better than baseline.")
else:
    print("Baseline performs better. Model needs improvement.")

# Year-wise test evaluation
test_results = test[["year"]].copy()
test_results["actual_NDVI"] = y_test.values
test_results["predicted_NDVI"] = predictions

print("\n========== YEAR-WISE MAE ==========")

for year, group in test_results.groupby("year"):

    year_mae = mean_absolute_error(
        group["actual_NDVI"],
        group["predicted_NDVI"]
    )

    print(year, "MAE:", round(year_mae, 4))

# Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/ndvi_random_forest.pkl"
)

print("\nModel saved successfully!")
print("Location: models/ndvi_random_forest.pkl")
