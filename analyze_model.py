
import joblib
import pandas as pd
import numpy as np

from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

# Load dataset
df = pd.read_csv("data/model_dataset.csv")

# Selected features
features = [
    "NDVI",
    "NDWI"
]

# Split training and testing data
train = df[df["split"].isin(["train", "test"])].copy()
test = df[df["split"] == "extra"].copy()

X_train = train[features]
y_train = train["target_NDVI"]

X_test = test[features]
y_test = test["target_NDVI"]

# Load final model
model = joblib.load(
    "models/ndvi_random_forest_final.pkl"
)

# Feature importance using permutation
print("\n========== FEATURE IMPORTANCE ==========")

importance = permutation_importance(
    model,
    X_test,
    y_test,
    n_repeats=10,
    random_state=42,
    scoring="neg_mean_absolute_error",
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance.importances_mean,
    "Std": importance.importances_std
}).sort_values("Importance", ascending=False)

print(importance_df.round(5).to_string(index=False))

# Prediction error analysis
predictions = model.predict(X_test)

results = test[
    ["point_id", "year", "period"]
].copy()

results["actual"] = y_test.values
results["predicted"] = predictions

results["error"] = (
    results["actual"] - results["predicted"]
)

results["absolute_error"] = results["error"].abs()

# Error by actual NDVI range
print("\n========== ERROR BY ACTUAL NDVI RANGE ==========")

results["NDVI_group"] = pd.cut(
    results["actual"],
    bins=[-1, 0.2, 0.4, 0.6, 1],
    labels=["Low", "Moderate", "High", "Very High"]
)

print(
    results.groupby(
        "NDVI_group",
        observed=False
    ).agg(
        records=("actual", "count"),
        MAE=("absolute_error", "mean"),
        Mean_Error=("error", "mean")
    ).round(4)
)

# Largest prediction errors
print("\n========== LARGEST PREDICTION ERRORS ==========")

print(
    results.nlargest(10, "absolute_error")
    .to_string(index=False)
)

# Prediction reliability analysis
print("\n========== PREDICTION RELIABILITY ==========")

thresholds = [0.10, 0.20, 0.30]

for threshold in thresholds:

    count = (
        results["absolute_error"] > threshold
    ).sum()

    percentage = (
        count / len(results)
    ) * 100

    print(
        f"Errors greater than {threshold:.2f}: "
        f"{count} ({percentage:.2f}%)"
    )

print("\nTotal predictions:", len(results))

print("\nAnalysis completed successfully!")
