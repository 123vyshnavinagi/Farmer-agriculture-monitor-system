
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("data/model_dataset.csv")
features = [
    "NDVI",
    "NDWI"
]

target = "target_NDVI"

# Train on 2019-2024
train = df[df["split"].isin(["train", "test"])].copy()

# Keep 2025 completely separate
test = df[df["split"] == "extra"].copy()

X_train = train[features]
y_train = train[target]

X_test = test[features]
y_test = test[target]

print("Training rows:", len(train))
print("2025 evaluation rows:", len(test))

model = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median", add_indicator=True)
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

print("\nTraining final evaluation model...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

# Model metrics
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

# Persistence baseline
baseline = X_test["NDVI"]

baseline_mae = mean_absolute_error(y_test, baseline)
baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline))

print("\n========== 2025 RESULTS ==========")
print("Random Forest MAE:", round(mae, 4))
print("Random Forest RMSE:", round(rmse, 4))
print("Random Forest R2:", round(r2, 4))

print("\n========== BASELINE ==========")
print("Baseline MAE:", round(baseline_mae, 4))
print("Baseline RMSE:", round(baseline_rmse, 4))

# Year-wise evaluation
results = test[["point_id", "year", "period"]].copy()
results["actual_NDVI"] = y_test.values
results["predicted_NDVI"] = predictions
results["baseline_NDVI"] = baseline.values

print("\n========== 2025 PREDICTIONS ==========")
print(results.head(10).to_string(index=False))

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/ndvi_random_forest_final.pkl"
)

results.to_csv(
    "data/ndvi_2025_predictions.csv",
    index=False
)

print("\nFinal evaluation model saved.")
print("2025 predictions saved.")
