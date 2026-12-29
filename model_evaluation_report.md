# FarmerFirst – ML Model Evaluation Report

## 1. Project Overview

**Project:** AI-Powered Vegetation Health and Drought Monitoring Using Satellite Data

**Study Area:** Aspari Mandal, Kurnool, Andhra Pradesh

**Model:** Random Forest Regressor

**Prediction Target:** Next-period NDVI

**Input Features:** NDVI and NDWI

**Dataset:** 300 cropland locations, covering 2019–2025.

## 2. Temporal Evaluation – 2025

The model was trained using historical data and evaluated on 2025 observations.

| Metric | Random Forest | Persistence Baseline |
|---|---:|---:|
| MAE | 0.0734 | 0.0787 |
| RMSE | 0.0997 | 0.1115 |
| R² | 0.7040 | 0.6295 |

**Observation:** The Random Forest model performed better than the persistence baseline across all three reported metrics.

## 3. Repeated Buffered Spatial Validation

The model was evaluated across five spatial validation runs using a 3 km buffer to reduce the influence of nearby training locations.

| Metric | Random Forest Mean | Baseline Mean |
|---|---:|---:|
| MAE | 0.0733 | 0.0775 |
| RMSE | 0.0977 | 0.1065 |
| R² | 0.7090 | 0.6542 |

### Individual Run Results

| Run | RF MAE | RF RMSE | RF R² |
|---|---:|---:|---:|
| 1 | 0.0689 | 0.0912 | 0.7541 |
| 2 | 0.0733 | 0.0964 | 0.7188 |
| 3 | 0.0715 | 0.0924 | 0.7171 |
| 4 | 0.0824 | 0.1149 | 0.6321 |
| 5 | 0.0702 | 0.0937 | 0.7229 |

**Observation:** The Random Forest model achieved lower average MAE and RMSE and higher average R² than the baseline. Performance varied across spatial splits, with Run 4 showing weaker results.

## 4. Prediction Error Analysis

On the 2025 evaluation dataset:

- Total evaluated predictions: 988
- Predictions with absolute error at or below 0.10 NDVI: 735
- Percentage: 74.39%

This describes the observed prediction errors. It is not a model confidence score.

## 5. Feature Importance

Permutation importance analysis:

| Feature | Importance |
|---|---:|
| NDVI | 0.08237 |
| NDWI | 0.03100 |

NDVI had a higher contribution to predictive performance than NDWI in this analysis.

## 6. Coordinate Verification

- Cropland sample locations: 300
- Recovered coordinate locations: 300
- Missing coordinate IDs: 0
- Unmatched coordinate IDs: 0
- Repeated sampling coordinate matches: 300/300

The recovered coordinates were reproduced consistently using the same Earth Engine sampling configuration.

**Limitation:** The original sampling execution did not save its coordinates. Therefore, exact historical coordinate identity cannot be independently confirmed.

## 7. Conclusion

The Random Forest model demonstrated promising next-period NDVI prediction performance and generally outperformed the persistence baseline in the reported temporal and buffered spatial evaluations.

However, performance varies across spatial splits. Further evaluation using additional years and independent geographical areas would help establish generalizability.

The current model predicts vegetation index values. It does not directly predict agricultural drought risk.

**Project status:** ML model evaluation documented. Dashboard integration and final system testing remain pending.