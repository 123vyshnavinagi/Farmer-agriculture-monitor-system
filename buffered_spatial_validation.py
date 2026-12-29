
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
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import BallTree

# Load datasets
df = pd.read_csv("data/model_dataset.csv")
coords = pd.read_csv("data/sample_points_coordinates.csv")

# Create spatial blocks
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

# Reproduce the original spatial split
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

train_points = coords.iloc[train_idx].copy()
test_points = coords.iloc[test_idx].copy()

# Apply a 3 km geographic buffer
EARTH_RADIUS_KM = 6371.0088
BUFFER_KM = 3

train_rad = np.radians(
    train_points[["latitude", "longitude"]].values
)

test_rad = np.radians(
    test_points[["latitude", "longitude"]].values
)

tree = BallTree(
    test_rad,
    metric="haversine"
)

distances, _ = tree.query(
    train_rad,
    k=1
)

nearest_distance_km = (
    distances[:, 0] * EARTH_RADIUS_KM
)

train_points["nearest_test_distance_km"] = (
    nearest_distance_km
)

# Retain only training points outside the buffer
filtered_train_points = train_points[
    train_points["nearest_test_distance_km"] >= BUFFER_KM
].copy()

filtered_train_ids = set(
    filtered_train_points["point_id"]
)

test_ids = set(
    test_points["point_id"]
)

# Verify no overlap
assert filtered_train_ids.isdisjoint(test_ids)

# Prepare training and testing records
train = df[
    (df["split"].isin(["train", "test"]))
    & (df["point_id"].isin(filtered_train_ids))
].copy()

test = df[
    (df["split"] == "extra")
    & (df["point_id"].isin(test_ids))
].copy()

if len(train) == 0 or len(test) == 0:
    raise ValueError("Training or testing data is empty.")

features = ["NDVI", "NDWI"]

X_train = train[features]
y_train = train["target_NDVI"]

X_test = test[features]
y_test = test["target_NDVI"]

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

# Train model
print("\nTraining buffered spatial model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

baseline = test["NDVI"].values

# Results
print("\n========== BUFFERED SPATIAL VALIDATION ==========")

print("Original training locations:", len(train_points))
print("Filtered training locations:", len(filtered_train_points))
print("Removed training locations:", len(train_points) - len(filtered_train_points))
print("Testing locations:", len(test_points))

print("Training records:", len(train))
print("Testing records:", len(test))

print("\n========== RANDOM FOREST ==========")

print("MAE:", round(mean_absolute_error(y_test, predictions), 4))

print(
    "RMSE:",
    round(np.sqrt(mean_squared_error(y_test, predictions)), 4)
)

print("R2:", round(r2_score(y_test, predictions), 4))

print("\n========== PERSISTENCE BASELINE ==========")

print("MAE:", round(mean_absolute_error(y_test, baseline), 4))

print(
    "RMSE:",
    round(np.sqrt(mean_squared_error(y_test, baseline)), 4)
)

print("R2:", round(r2_score(y_test, baseline), 4))

# Save separately
output = test[
    ["point_id", "year", "period"]
].copy()

output["actual_NDVI"] = y_test.values
output["predicted_NDVI"] = predictions
output["baseline_NDVI"] = baseline

output.to_csv(
    "data/buffered_spatial_predictions.csv",
    index=False
)

print("\nSaved: data/buffered_spatial_predictions.csv")
