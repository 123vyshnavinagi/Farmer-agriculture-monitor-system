# 🌱 FarmerFirst – AI-Powered Vegetation Health and Drought Monitoring

FarmerFirst is an AI-powered agricultural monitoring prototype that uses satellite imagery, environmental data and machine learning to monitor vegetation health, identify preliminary drought warning signals and predict short-term vegetation changes.

The project focuses on **Aspari Mandal, Kurnool District, Andhra Pradesh, India**.

## 🎯 Project Objective

The main objective of FarmerFirst is to help monitor agricultural conditions using satellite-based environmental indicators and machine learning.

The system aims to:

- Monitor crop and vegetation health using NDVI.
- Analyze rainfall patterns.
- Monitor land surface temperature.
- Identify preliminary agricultural drought warning signals.
- Predict short-term vegetation index changes using a Random Forest model.
- Present environmental information through an interactive dashboard.

## 🛰️ Data Sources

The project uses the following satellite and environmental datasets:

| Data source | Purpose |
|---|---|
| Sentinel-2 | Vegetation monitoring using NDVI |
| CHIRPS | Rainfall analysis |
| MODIS | Land Surface Temperature (LST) |
| Google Earth Engine | Satellite data processing and extraction |

The analysis focuses on the Kharif season (June–October).

## 🤖 Machine Learning

FarmerFirst uses a **Random Forest Regression model** to predict the next-period NDVI value.

### Model features
- NDVI
- NDWI

### Model evaluation

The final model was evaluated using historical data and compared with a baseline model.

| Metric | Random Forest |
|---|---:|
| MAE | 0.0734 |
| RMSE | 0.0997 |
| R² Score | 0.7040 |

The model achieved better evaluation results than the baseline model on the 2025 test dataset.

Spatial validation was also performed to assess model performance across different geographic locations.

**Note:** The model predicts vegetation index changes (NDVI), not drought directly.

## 📊 Dashboard Features

The project includes an interactive Streamlit dashboard with:

- **Overview:** Key environmental indicators.
- **Trends:** Historical vegetation, rainfall and temperature analysis.
- **Vegetation Map:** Geographic visualization of vegetation health.
- **Drought Assessment:** Preliminary drought warning signals.
- **ML Predictions:** Historical actual and predicted NDVI comparisons.
- **About:** Project information and data sources.

## 🛠️ Technologies Used

- Python
- Streamlit
- Google Earth Engine
- Sentinel-2
- CHIRPS
- MODIS
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Folium
- Rasterio

## 📁 Project Structure

```text
Farmer-agriculture-monitor-system/
│
├── app/
│   └── dashboard.py
│
├── data/
│   ├── aspari_mandal_boundary.geojson
│   ├── combined_historical_data.csv
│   ├── drought_risk_assessment_complete_ndvi.csv
│   ├── model_dataset.csv
│   ├── ndvi_2025_predictions.csv
│   └── ndvi_aspari_2025.tif
│
├── scripts/
│   └── Python analysis, validation and ML scripts
│
├── reports/
│   └── model_evaluation_report.md
│
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/123vyshnavinagi/Farmer-agriculture-monitor-system.git
```

### 2. Open the project directory

```bash
cd Farmer-agriculture-monitor-system
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the dashboard

```bash
streamlit run app/dashboard.py
```

The dashboard will open in your web browser.

## ⚠️ Current Limitations

- The current dashboard uses previously processed satellite and environmental datasets rather than continuous live updates.
- The ML model predicts NDVI changes and does not directly predict drought.
- The displayed 2025 predictions are historical evaluation results, not real-time field predictions.
- The system requires further validation using real agricultural field observations.
- Personalized farm-level recommendations are not yet implemented.

## 🚀 Future Improvements

- Integrate regularly updated satellite observations.
- Improve vegetation prediction accuracy.
- Explore direct agricultural drought-risk prediction.
- Add farm-level monitoring.
- Validate predictions using ground-level agricultural data.
- Develop farmer-friendly recommendations.

## 📍 Project Location

**Aspari Mandal, Kurnool District, Andhra Pradesh, India.**

## 👩‍💻 Project Status

FarmerFirst is a working research and development prototype featuring satellite-based environmental analysis, machine learning-based NDVI prediction and an interactive Streamlit dashboard.

Further development and real-world validation are required before operational agricultural use.

---

**FarmerFirst – Using Satellite Data and AI to Support Agricultural Monitoring.**
