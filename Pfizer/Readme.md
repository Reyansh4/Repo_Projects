## 🧬 Clinical Trial Analytics & Forecasting

**Comprehensive toolkit for enrollment forecasting, dropout prediction, anomaly detection, biomarker analysis, geospatial mapping, and regulatory automation for clinical trials.**

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Modules & Notebooks](#modules--notebooks)
- [Data Requirements](#data-requirements)
- [Usage Examples](#usage-examples)
- [Outputs](#outputs)
- [Troubleshooting](#troubleshooting)
- [Tech Stack](#tech-stack)
- [Contributing](#contributing)
- [License](#license)

---

## 🎯 Overview

This project provides a comprehensive suite of analytics tools for clinical trial management, from enrollment forecasting to regulatory submission preparation. Each module is designed to work independently and can be integrated into existing clinical data management workflows.

### Key Capabilities

- **📊 Enrollment Forecasting**: Predict future enrollment rates using time series models (Prophet, ARIMA)
- **👥 Dropout Prediction**: Identify patients at risk of withdrawal using survival analysis
- **🎲 Adaptive Trial Simulation**: Monte Carlo simulation for trial design optimization
- **🚨 Anomaly Detection**: Flag data quality issues in site metrics and safety data
- **🧪 Biomarker Analysis**: Longitudinal biomarker tracking and survival correlation
- **🗺️ Geospatial Mapping**: Interactive maps for site selection and recruitment optimization
- **📄 Regulatory Automation**: Auto-generate CDISC SDTM/ADaM-compliant datasets

---

## ✨ Features

- **Modular Design**: Each notebook/module runs independently
- **Robust Path Handling**: Works from any directory context
- **Production-Ready**: Handles missing data, validation, and error reporting
- **Visualization**: Interactive maps (Folium), static plots (Matplotlib), and dashboards (Plotly)
- **CDISC Compliance**: Regulatory automation generates SDTM/ADaM-like datasets
- **De-identification**: Built-in PHI removal and hashing for privacy compliance

---

## 💻 Installation

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd Pfizer
```

### Step 2: Create Virtual Environment (Recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Required Packages

- `pandas` - Data manipulation
- `numpy` - Numerical computing
- `scikit-learn` - Machine learning models
- `xgboost` - Gradient boosting
- `prophet` - Time series forecasting
- `matplotlib`, `seaborn`, `plotly` - Data visualization
- `geopandas`, `folium` - Geospatial analysis
- `lifelines` - Survival analysis
- `nbformat` - Jupyter notebook support

---

## 🚀 Quick Start

### 1. Start Jupyter Notebook

```bash
jupyter notebook
```

### 2. Open a Notebook

Navigate to `notebooks/` and open any notebook:
- `enrollment_forecast.ipynb` - Forecast patient enrollment
- `dropout_prediction.ipynb` - Predict patient dropout risk
- `adaptive_trial_simulation.ipynb` - Simulate adaptive trial designs
- `anamoly_detection.ipynb` - Detect data anomalies
- `biomarker_analysis.ipynb` - Analyze biomarker patterns
- `geospatial_recruitement.ipynb` - Visualize site recruitment
- `regulatory_automation.ipynb` - Generate CDISC datasets

### 3. Run All Cells

Each notebook is self-contained. Simply run all cells sequentially. The first cell sets up the environment and imports required modules.

---

## 📁 Project Structure

```
Pfizer/
│
├── data/
│   ├── raw/                         # Input datasets (CSV)
│   │   ├── enrollment_data.csv
│   │   ├── site_metrics.csv
│   │   ├── patient_biomarkers.csv
│   │   ├── adverse_events.csv
│   │   ├── geo_sites.csv
│   │   └── competitor_trials.csv
│   └── processed/                   # Cleaned/transformed data
│
├── notebooks/
│   ├── enrollment_forecast.ipynb
│   ├── dropout_prediction.ipynb
│   ├── adaptive_trial_simulation.ipynb
│   ├── anamoly_detection.ipynb
│   ├── biomarker_analysis.ipynb
│   ├── geospatial_recruitement.ipynb
│   ├── regulatory_automation.ipynb
│   └── data_exploration.ipynb
│
├── src/
│   ├── feature_engineering.py      # Feature creation utilities
│   ├── model_training.py           # Model training & evaluation
│   ├── data_preprocessing.py       # Data cleaning utilities
│   ├── simulation_engine.py        # Adaptive trial simulation
│   ├── anamoly_detection.py        # Anomaly detection algorithms
│   ├── biomarker_analysis.py        # Biomarker analysis functions
│   ├── geo_mapping.py              # Geospatial mapping utilities
│   └── regulatory_automation.py    # CDISC dataset generation
│
├── results/
│   ├── figures/                     # Static plots (PNG)
│   ├── metrics/                     # Model performance metrics
│   ├── maps/                        # Interactive maps (HTML, GeoJSON)
│   ├── models/                      # Trained model outputs
│   ├── reports/                     # Analysis reports
│   ├── simulation/                  # Simulation results
│   └── regulatory/                  # CDISC datasets & validation
│
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

---

## 📚 Modules & Notebooks

### 1. Enrollment Forecasting
**Notebook**: `notebooks/enrollment_forecast.ipynb`  
**Module**: `src/model_training.py`, `src/feature_engineering.py`

Forecasts site-level and global patient enrollment using time series models.

**Key Features:**
- Prophet-based forecasting with seasonality detection
- Random Forest regression for enrollment prediction
- Site-level and trial-level aggregation
- Visualization of enrollment trends and forecasts

**Outputs:**
- Forecast plots (HTML/PNG)
- Enrollment predictions (CSV)
- Model performance metrics

---

### 2. Dropout Prediction
**Notebook**: `notebooks/dropout_prediction.ipynb`

Predicts patient withdrawal risk using logistic regression and survival analysis.

**Key Features:**
- Logistic regression for dropout classification
- Kaplan-Meier survival curves by treatment arm
- Cox proportional hazards modeling
- Risk factor identification

**Outputs:**
- Classification metrics (accuracy, F1, ROC-AUC)
- Survival curves (PNG)
- Risk factor reports

---

### 3. Adaptive Trial Simulation
**Notebook**: `notebooks/adaptive_trial_simulation.ipynb`  
**Module**: `src/simulation_engine.py`

Monte Carlo simulation for adaptive trial design optimization.

**Key Features:**
- Sample size re-estimation scenarios
- Interim analysis trigger probabilities
- Power and effect size calculations
- Enrollment rate estimation from historical data

**Outputs:**
- Simulation results (CSV)
- Power analysis plots
- Trial design recommendations

---

### 4. Anomaly Detection
**Notebook**: `notebooks/anamoly_detection.ipynb`  
**Module**: `src/anamoly_detection.py`

Flags outliers in site logs, biomarker data, and adverse events.

**Key Features:**
- Isolation Forest for site anomaly detection
- Z-score analysis for biomarker outliers
- Event frequency anomaly detection
- Automated anomaly reporting

**Outputs:**
- Anomaly reports (CSV)
- Visualization plots
- Site flags and recommendations

---

### 5. Biomarker Analysis
**Notebook**: `notebooks/biomarker_analysis.ipynb`  
**Module**: `src/biomarker_analysis.py`

Performs exploratory biomarker analysis and survival correlation.

**Key Features:**
- Longitudinal biomarker tracking
- Mixed-effects modeling
- Kaplan-Meier analysis by biomarker quantiles
- Cox PH models with biomarker covariates

**Outputs:**
- Biomarker distribution plots
- Survival curves by biomarker levels
- Statistical model summaries

---

### 6. Geospatial Recruitment Mapping
**Notebook**: `notebooks/geospatial_recruitement.ipynb`  
**Module**: `src/geo_mapping.py`

Builds interactive maps and heatmaps for site selection optimization.

**Key Features:**
- Folium cluster maps with site enrollment data
- Heatmaps of enrollment velocity
- Travel time vs. recruitment analysis
- Site catchment buffer zones (GeoJSON)

**Outputs:**
- Interactive maps (HTML)
- GeoJSON buffers
- Recruitment vs. travel plots (PNG)

---

### 7. Regulatory Automation
**Notebook**: `notebooks/regulatory_automation.ipynb`  
**Module**: `src/regulatory_automation.py`

Auto-generates CDISC SDTM/ADaM-compliant datasets for regulatory submission.

**Key Features:**
- SDTM domain creation (DM, AE, LB, VS)
- ADaM dataset derivation (ADSL, ADAE, ADLB)
- Data de-identification (PHI hashing)
- Validation checks (required variables, duplicates, missingness)
- Data dictionary generation

**Outputs:**
- SDTM domains (DM.csv, AE.csv, LB.csv)
- ADaM datasets (ADSL.csv, ADAE.csv, ADLB.csv)
- Validation report (CSV)
- Data dictionary (CSV)
- Export manifest (JSON)

**Note**: This is a lightweight Python implementation for demonstration. For production regulatory submissions, consider using SAS with CDISC macros or OpenCDISC.

---

## 📊 Data Requirements

### Input Files (in `data/raw/`)

#### `enrollment_data.csv`
- Columns: `trial_id`, `site_id`, `region`, `disease_area`, `date`, `enrolled_patients`, etc.
- Purpose: Daily enrollment tracking by site

#### `site_metrics.csv`
- Columns: `site_id`, `investigator_experience_years`, `prior_trials`, `avg_patient_retention`, `avg_query_resolution_time`, `socioeconomic_index`
- Purpose: Site performance metrics

#### `patient_biomarkers.csv`
- Columns: `patient_id`, `visit_date`, `biomarker_A`, `biomarker_B`, `response_score`, `treatment_arm`, `gender`, etc.
- Purpose: Longitudinal biomarker measurements

#### `adverse_events.csv`
- Columns: `patient_id`, `event_type`, `severity`, `onset_date`, etc.
- Purpose: Safety event tracking

#### `geo_sites.csv`
- Columns: `site_id`, `lat`, `lon`, `region`, `avg_travel_time_hr`, `nearby_population_density`, `minority_percentage`
- Purpose: Geographic site information

#### `competitor_trials.csv`
- Columns: Trial metadata for competitive analysis
- Purpose: Context for enrollment forecasting

### Data Format

- All files should be CSV format with headers
- Dates in ISO format (YYYY-MM-DD) or parseable format
- Missing values as empty cells or NaN
- Consistent site_id/patient_id encoding across files

---

## 💡 Usage Examples

### Example 1: Forecast Enrollment

```python
from src.model_training import train_prophet_model, evaluate_regression
from src.feature_engineering import create_lag_rolling_features

# Load and prepare data
df = pd.read_csv("data/raw/enrollment_data.csv")

# Create features
df_features = create_lag_rolling_features(df)

# Train Prophet model
model, forecast = train_prophet_model(df_features)
```

### Example 2: Detect Site Anomalies

```python
from src.anamoly_detection import detect_site_anomalies, load_data

# Load site data
site_df, _, _ = load_data()

# Detect anomalies
anomalies = detect_site_anomalies(site_df, contamination=0.1)

# Filter flagged sites
flagged_sites = anomalies[anomalies["is_anomaly"] == 1]
```

### Example 3: Generate CDISC Datasets

```python
from src.regulatory_automation import run_regulatory_automation

# Run full pipeline
result = run_regulatory_automation(
    deidentify=True,
    hash_salt="project_salt_2025"
)

# Access generated files in results/regulatory/
# - DM.csv, AE.csv, LB.csv (SDTM)
# - ADSL.csv, ADAE.csv, ADLB.csv (ADaM)
```

---

## 📤 Outputs

### Location: `results/`

- **`figures/`**: Static plots (PNG format)
  - Enrollment forecasts
  - Survival curves
  - Biomarker distributions
  
- **`maps/`**: Interactive maps (HTML, GeoJSON)
  - Site cluster maps
  - Enrollment heatmaps
  - Site buffers

- **`models/`**: Trained model artifacts
  - Saved model files (joblib/pickle)
  - Model metadata

- **`regulatory/`**: CDISC datasets
  - SDTM domains (CSV)
  - ADaM datasets (CSV)
  - Validation reports
  - Data dictionaries

- **`simulation/`**: Trial simulation results
  - Monte Carlo output (CSV)
  - Power analysis summaries

- **`metrics/`**: Performance metrics
  - Model evaluation scores
  - Cross-validation results

---

## 🔧 Troubleshooting

### Common Issues

#### 1. ModuleNotFoundError: No module named 'src'

**Solution**: Make sure you're running notebooks from the project root or using the path detection code in the first cell. All notebooks include automatic path detection.

**Check**: The first cell should set `ROOT` variable and add it to `sys.path`.

#### 2. FileNotFoundError for data files

**Solution**: Ensure you're using `ROOT / "data" / "raw"` instead of relative paths. All modules use dynamic path detection.

#### 3. Import errors after code changes

**Solution**: The notebooks include `importlib.reload()` functionality. Restart the kernel and re-run the first cell, or use the reload logic provided.

#### 4. Prophet installation issues

**Solution**: Prophet can be tricky on Windows. Try:
```bash
pip install prophet --upgrade
# Or use conda:
conda install -c conda-forge prophet
```

#### 5. GeoPandas installation issues

**Solution**: GeoPandas requires GDAL. On Windows, use conda:
```bash
conda install geopandas
```

#### 6. Plotly display issues in Jupyter

**Solution**: Install nbformat:
```bash
pip install nbformat>=4.2.0
```

### Getting Help

- Check notebook cell outputs for error messages
- Verify all data files exist in `data/raw/`
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Review module docstrings for function usage

---

## 🛠️ Tech Stack

### Core Libraries

| Category | Libraries |
|----------|-----------|
| **Data Processing** | pandas, numpy |
| **Machine Learning** | scikit-learn, xgboost |
| **Time Series** | prophet, statsmodels |
| **Visualization** | matplotlib, seaborn, plotly |
| **Geospatial** | geopandas, folium |
| **Survival Analysis** | lifelines |
| **Utilities** | joblib, pathlib |

### Python Version

- **Minimum**: Python 3.10
- **Recommended**: Python 3.11 or higher

---

## 🤝 Contributing

We welcome contributions! Here's how you can help:

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature/new-feature`
3. **Make your changes**: Follow existing code style
4. **Test your changes**: Run notebooks and verify outputs
5. **Commit with clear messages**: `git commit -m "Add new feature"`
6. **Push and create Pull Request**

### Code Style

- Follow PEP 8 Python style guidelines
- Use type hints where possible
- Add docstrings to functions
- Keep notebooks well-documented with markdown cells

---

## 📄 License

This project is for demonstration and educational purposes. Please ensure compliance with:
- Data privacy regulations (HIPAA, GDPR) if using real patient data
- Regulatory guidelines (FDA, EMA) for clinical trial submissions
- Institutional review board (IRB) requirements

**Note**: The regulatory automation module generates CDISC-like datasets but should be validated against official CDISC standards before regulatory use.

---

## 📞 Support

For questions or issues:
1. Check the [Troubleshooting](#troubleshooting) section
2. Review notebook documentation and docstrings
3. Open an issue in the repository

---

## 🎯 Execution Workflow

Each notebook/module can be run independently. Suggested order:

1. **Data Exploration** → Understand your data
2. **Enrollment Forecasting** → Predict enrollment rates
3. **Dropout Prediction** → Identify at-risk patients
4. **Anomaly Detection** → Clean site data
5. **Biomarker Analysis** → Analyze treatment response
6. **Geospatial Mapping** → Optimize site selection
7. **Adaptive Trial Simulation** → Design optimization
8. **Regulatory Automation** → Prepare submission datasets

---

## ⚠️ Important Notes

- **Synthetic Data**: The included datasets are synthetic and should not be used for real clinical decisions
- **Regulatory Use**: The regulatory automation tools are demonstration implementations. For production submissions, use validated CDISC tools (SAS, OpenCDISC)
- **De-identification**: Always enable de-identification (`deidentify=True`) when processing real patient data
- **Validation**: Review all generated datasets for accuracy before use

---

**Last Updated**: 2025  
**Version**: 1.0  
**Status**: Active Development
