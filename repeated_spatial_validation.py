
import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.neighbors import BallTree

# --------------------------------------------------
# 1. Load dataset and coordinates
# --------------------------------------------------

df = pd.read_csv("data/model_dataset.csv")
coords = pd.read_csv("data/sample_points_coordinates.csv")

df = df.merge(coords, on="point_id", how="inner")

print("Dataset rows:", len(df))
print("Unique locations:", df["point_id"].nunique())

# --------------------------------------------------
# 2. Create spatial blocks
# --------------------------------------------------

BLOCK_SIZE = 0.03

min_lon = df["longitude"].min()
min_lat = df["latitude"].min()

df["block_x"] = np.floor(
    (df["longitude"] - min_lon) / BLOCK_SIZE
).astype(int)

df["block_y"] = np.floor(
    (df["latitude"] - min_lat) / BLOCK_SIZE
).astype(int)

df["spatial_block"] = (
    df["block_x"].astype(str)
    + "_"
    + df["block_y"].astype(str)
)

locations = (
    df[["point_id", "longitude", "latitude", "spatial_block"]]
    .drop_duplicates("point_id")
    .reset_index(drop=True)
)

# --------------------------------------------------
# 3. Validation settings
# --------------------------------------------------

FEATURES = ["NDVI", "NDWI"]
BUFFER_KM = 3
N_SPLITS = 5

results = []

splitter = GroupShuffleSplit(
    n_splits=N_SPLITS,
    test_size=0.20,
    random_state=100
)

# --------------------------------------------------
# 4. Repeat spatial validation
# --------------------------------------------------

for run, (train_idx, test_idx) in enumerate(
    splitter.split(
        locations,
        groups=locations["spatial_block"]
    ),
    start=1
):

    print("\n" + "=" * 50)
    print(f"SPATIAL VALIDATION RUN {run}")
    print("=" * 50)

    train_locations = locations.iloc[train_idx].copy()
    test_locations = locations.iloc[test_idx].copy()

    # Apply 3 km geographical buffer
    test_coords_rad = np.radians(
        test_locations[["latitude", "longitude"]].values
    )

    train_coords_rad = np.radians(
        train_locations[["latitude", "longitude"]].values
    )

    tree = BallTree(
        test_coords_rad,
        metric="haversine"
    )

    distances, _ = tree.query(
        train_coords_rad,
        k=1
    )

    nearest_distance_km = distances.flatten() * 6371.0

    train_locations = train_locations[
        nearest_distance_km >= BUFFER_KM
    ]

    train_ids = train_locations["point_id"].unique()
    test_ids = test_locations["point_id"].unique()

    # Historical training data: 2019–2024
    train_data = df[
        (df["split"].isin(["train", "test"]))
        & (df["point_id"].isin(train_ids))
    ].copy()

    # 2025 testing data
    test_data = df[
        (df["split"] == "extra")
        & (df["point_id"].isin(test_ids))
    ].copy()

    if len(train_data) == 0 or len(test_data) == 0:
        print("Skipped: insufficient data.")
        continue

    X_train = train_data[FEATURES]
    y_train = train_data["target_NDVI"]

    X_test = test_data[FEATURES]
    y_test = test_data["target_NDVI"]

    # --------------------------------------------------
    # 5. Train Random Forest
    # --------------------------------------------------

    model = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        ),
        (
            "rf",
            RandomForestRegressor(
                n_estimators=300,
                max_depth=15,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1
            )
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # --------------------------------------------------
    # 6. Persistence baseline
    # --------------------------------------------------

    baseline_predictions = X_test["NDVI"].values

    # --------------------------------------------------
    # 7. Calculate metrics
    # --------------------------------------------------

    rf_mae = mean_absolute_error(
        y_test,
        predictions
    )

    rf_rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    rf_r2 = r2_score(
        y_test,
        predictions
    )

    baseline_mae = mean_absolute_error(
        y_test,
        baseline_predictions
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(y_test, baseline_predictions)
    )

    baseline_r2 = r2_score(
        y_test,
        baseline_predictions
    )

    result = {
        "Run": run,
        "Train_Locations": len(train_ids),
        "Test_Locations": len(test_ids),
        "Train_Records": len(train_data),
        "Test_Records": len(test_data),
        "RF_MAE": rf_mae,
        "RF_RMSE": rf_rmse,
        "RF_R2": rf_r2,
        "Baseline_MAE": baseline_mae,
        "Baseline_RMSE": baseline_rmse,
        "Baseline_R2": baseline_r2
    }

    results.append(result)

    print("Training locations:", len(train_ids))
    print("Testing locations:", len(test_ids))
    print("Training records:", len(train_data))
    print("Testing records:", len(test_data))

    print("\nRandom Forest:")
    print("MAE:", round(rf_mae, 4))
    print("RMSE:", round(rf_rmse, 4))
    print("R2:", round(rf_r2, 4))

    print("\nPersistence Baseline:")
    print("MAE:", round(baseline_mae, 4))
    print("RMSE:", round(baseline_rmse, 4))
    print("R2:", round(baseline_r2, 4))

# --------------------------------------------------
# 8. Save and summarize results
# --------------------------------------------------

results_df = pd.DataFrame(results)

if len(results_df) > 0:

    results_df.to_csv(
        "data/repeated_spatial_validation_results.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("REPEATED SPATIAL VALIDATION SUMMARY")
    print("=" * 60)

    metric_columns = [
        "RF_MAE",
        "RF_RMSE",
        "RF_R2",
        "Baseline_MAE",
        "Baseline_RMSE",
        "Baseline_R2"
    ]

    print("\nMean metrics:")
    print(results_df[metric_columns].mean().round(4))

    print("\nStandard deviation:")
    print(results_df[metric_columns].std().round(4))

    print(
        "\nResults saved to "
        "data/repeated_spatial_validation_results.csv"
    )

else:
    print("\nNo successful validation runs.")
