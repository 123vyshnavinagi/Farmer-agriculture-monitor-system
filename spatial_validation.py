
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load datasets
df = pd.read_csv("data/model_dataset.csv")
coords = pd.read_csv("data/sample_points_coordinates.csv")

# Merge coordinates
df = df.merge(
    coords,
    on="point_id",
    how="left",
    validate="many_to_one"
)

if df[["longitude", "latitude"]].isnull().any().any():
    raise ValueError("Some sample points have missing coordinates.")

# Create spatial blocks of approximately 3 km
BLOCK_SIZE = 0.03

coords["block_x"] = np.floor(
    (coords["longitude"] - coords["longitude"].min())
    / BLOCK_SIZE
)

coords["block_y"] = np.floor(
    (coords["latitude"] - coords["latitude"].min())
    / BLOCK_SIZE
)

coords["spatial_block"] = (
    coords["block_x"].astype(str)
    + "_"
    + coords["block_y"].astype(str)
)

# Split entire spatial blocks
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(
        coords,
        groups=coords["spatial_block"]
    )
)

train_points = set(
    coords.iloc[train_idx]["point_id"]
)

test_points = set(
    coords.iloc[test_idx]["point_id"]
)

# Verify no point overlap
assert train_points.isdisjoint(test_points)

# Historical training records from training locations only
train = df[
    (df["split"].isin(["train", "test"]))
    & (df["point_id"].isin(train_points))
].copy()

# 2025 evaluation records from unseen locations only
test = df[
    (df["split"] == "extra")
    & (df["point_id"].isin(test_points))
].copy()

if len(train) == 0 or len(test) == 0:
    raise ValueError("Training or testing dataset is empty.")

features = ["NDVI", "NDWI"]
target = "target_NDVI"

X_train = train[features]
y_train = train[target]

X_test = test[features]
y_test = test[target]

# Build model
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

# Train only on training locations
print("\nTraining spatial validation model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

# Persistence baseline
baseline = test["NDVI"].values

# Results
print("\n========== SPATIAL VALIDATION ==========")

print("Spatial blocks:", coords["spatial_block"].nunique())
print("Training locations:", len(train_points))
print("Testing locations:", len(test_points))

print("Training records:", len(train))
print("Testing records:", len(test))

print("\n========== RANDOM FOREST ==========")

print(
    "MAE:",
    round(mean_absolute_error(y_test, predictions), 4)
)

print(
    "RMSE:",
    round(np.sqrt(mean_squared_error(y_test, predictions)), 4)
)

print(
    "R2:",
    round(r2_score(y_test, predictions), 4)
)

print("\n========== PERSISTENCE BASELINE ==========")

print(
    "MAE:",
    round(mean_absolute_error(y_test, baseline), 4)
)

print(
    "RMSE:",
    round(np.sqrt(mean_squared_error(y_test, baseline)), 4)
)

print(
    "R2:",
    round(r2_score(y_test, baseline), 4)
)

# Save predictions separately
output = test[
    ["point_id", "year", "period", "longitude", "latitude"]
].copy()

output["actual_NDVI"] = y_test.values
output["predicted_NDVI"] = predictions
output["baseline_NDVI"] = baseline

output.to_csv(
    "data/spatial_validation_predictions.csv",
    index=False
)

print("\nPredictions saved:")
print("data/spatial_validation_predictions.csv")
