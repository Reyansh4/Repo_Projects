# 🎮 Game Analytics Project — Player Insights & Revenue Forecasting

This project simulates and analyzes a **live-service video game** dataset to uncover insights on **player behavior, retention, and monetization**.  
It mimics a real-world game analytics workflow — from raw event data to SQL queries, dashboards, and revenue forecasting models.

---

## 🧩 Project Overview

### Objective
Build a complete data-driven analytics system for a free-to-play game to:
- Analyze **player engagement, retention, and progression**.
- Evaluate **CRM campaign performance** through A/B testing.
- Forecast **in-game currency revenue** and guide **feature design decisions**.
- Perform **player segmentation** using machine learning.

### Key Deliverables
- Synthetic dataset (`/data/raw/`) with player, session, transaction, and campaign data
- SQL scripts for player engagement and retention analysis
- Python analytics scripts for segmentation, A/B testing, and forecasting
- Jupyter notebooks for data cleaning, exploration, and visualization
- Visual dashboards with player segments and revenue forecasts

---

## 📁 Repository Structure

```
Ubisoft/
├── data/
│   ├── raw/                 # Original CSV datasets
│   │   ├── players.csv
│   │   ├── sessions.csv
│   │   ├── transactions.csv
│   │   └── crm_campaigns.csv
│   └── processed/           # Cleaned datasets
│       ├── players_clean.csv
│       ├── sessions_clean.csv
│       ├── transactions_clean.csv
│       └── crm_campaigns_clean.csv
├── notebooks/               # Jupyter notebooks for analysis
│   ├── data_cleaning.ipynb
│   ├── retention_analysis.ipynb
│   ├── monetization.ipynb
│   └── feature_impact.ipynb
├── scripts/                 # Python scripts for automated analysis
│   ├── player_segmentation.py
│   ├── feature_impact_analysis.py
│   └── forecasting_model.py
├── sql/                     # SQL queries for data analysis
│   ├── player_engagement.sql
│   ├── retention_segmwnts.sql
│   └── crm_ab_test.sql
├── dashboards/              # Generated visualizations
│   ├── player_segments.png
│   └── revenue_forecast_prophet.png
├── venv/                    # Python virtual environment
├── requirerments.txt        # Python dependencies
└── Readme.md                # This file
```

---

## 📊 Data Description

### Raw Data Files

1. **players.csv** - Player demographic and registration information
2. **sessions.csv** - Game session data including:
   - Session start/end timestamps
   - XP and currency earned per session
   - Player session history
3. **transactions.csv** - In-game purchase transactions:
   - Transaction timestamps
   - Real money spent
   - Transaction types
4. **crm_campaigns.csv** - CRM campaign A/B test results:
   - Campaign variants (control/treatment)
   - Player responses to campaigns
   - Campaign performance metrics

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.7+
- pip package manager

### Installation Steps

1. **Clone the repository** (if applicable) or navigate to the project directory:
   ```bash
   cd C:\RohitDir\Projects\Ubisoft
   ```

2. **Create and activate a virtual environment**:
   ```bash
   # Windows PowerShell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   
   # Windows CMD
   venv\Scripts\activate.bat
   
   # Linux/Mac
   python -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirerments.txt
   ```

   Note: If Prophet installation fails, the forecasting script will automatically fall back to ARIMA.

---

## 💻 Usage

### Running Python Scripts

All scripts use absolute paths, so they can be run from any directory within the project:

#### 1. Player Segmentation
Identifies player segments using KMeans clustering based on engagement and spending patterns:
```bash
python scripts/player_segmentation.py
```
**Output:**
- Console: Segment statistics (avg sessions played, total spent per segment)
- Dashboard: `dashboards/player_segments.png` - Visualization of player clusters

#### 2. Feature Impact Analysis (A/B Testing)
Analyzes CRM campaign effectiveness through statistical testing:
```bash
python scripts/feature_impact_analysis.py
```
**Output:**
- Console: A/B test results showing:
  - Control vs treatment response rates
  - Uplift percentages
  - Statistical significance (p-values)

#### 3. Revenue Forecasting
Forecasts future revenue trends using Prophet (or ARIMA if Prophet unavailable):
```bash
python scripts/forecasting_model.py
```
**Output:**
- Console: Model training progress and save confirmation
- Dashboard: `dashboards/revenue_forecast_prophet.png` or `revenue_forecast_arima.png` - Revenue forecast with confidence intervals

### Using Jupyter Notebooks

1. **Start Jupyter Notebook**:
   ```bash
   jupyter notebook
   ```

2. **Open notebooks** from the `notebooks/` directory:
   - `data_cleaning.ipynb` - Data preprocessing and cleaning workflows
   - `retention_analysis.ipynb` - Player retention analysis
   - `monetization.ipynb` - Revenue and spending pattern analysis
   - `feature_impact.ipynb` - Deep dive into campaign A/B tests

### Running SQL Queries

The SQL queries in `/sql/` are designed for SQLite/PostgreSQL. To use them:

1. **Load CSV data into your database** (or use SQLite with CSV import)
2. **Execute queries**:
   - `player_engagement.sql` - Daily/Monthly Active Users, session metrics
   - `retention_segmwnts.sql` - Player retention cohorts
   - `crm_ab_test.sql` - Campaign performance analysis

---

## 📈 Analytics Capabilities

### Player Segmentation (`player_segmentation.py`)
- **Method**: KMeans clustering (default: 4 segments)
- **Features**: Sessions played, avg XP, avg currency earned, total spent, purchase count
- **Output**: Player clusters visualized by engagement vs spending

### A/B Testing (`feature_impact_analysis.py`)
- **Method**: Independent t-tests (Welch's t-test for unequal variances)
- **Metrics**: Response rates, uplift, statistical significance
- **Campaigns**: welcome_bundle, returning_player_offer, season_pass_promo

### Revenue Forecasting (`forecasting_model.py`)
- **Method**: Prophet (Facebook's time series forecasting) or ARIMA fallback
- **Features**: Daily seasonality, weekly seasonality
- **Output**: 60-day revenue forecast with confidence intervals

---

## 🛠️ Technologies Used

- **Python**: Data analysis and machine learning
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computations
- **Scikit-learn**: Machine learning (KMeans, preprocessing)
- **Prophet**: Time series forecasting
- **Statsmodels**: Statistical modeling (ARIMA fallback)
- **SciPy**: Statistical tests
- **Matplotlib**: Data visualization
- **Jupyter**: Interactive analysis notebooks
- **SQL**: Data querying and aggregation

---

## 📝 Script Details

### `player_segmentation.py`
Performs unsupervised learning to identify distinct player segments:
- Aggregates session and transaction data per player
- Standardizes features for clustering
- Visualizes segments in 2D space (Sessions Played vs Total Spent)

### `feature_impact_analysis.py`
Evaluates CRM campaign effectiveness:
- Splits data by campaign and variant
- Compares treatment vs control groups
- Calculates statistical significance and business impact

### `forecasting_model.py`
Predicts future revenue trends:
- Aggregates daily revenue from transactions
- Trains time series model (Prophet or ARIMA)
- Generates forecasts with uncertainty intervals

---

## 📊 Output & Dashboards

All visualizations are saved to the `dashboards/` directory:
- **player_segments.png**: KMeans clustering visualization showing player segments
- **revenue_forecast_prophet.png**: Revenue forecast with Prophet model
- **revenue_forecast_arima.png**: Revenue forecast with ARIMA model (if Prophet unavailable)

---

## 🔧 Troubleshooting

### Common Issues

1. **FileNotFoundError**: Scripts automatically resolve paths from their location. Ensure you're in the project root or have activated the virtual environment.

2. **Prophet Installation Issues**: The forecasting script will automatically use ARIMA if Prophet is unavailable. Both models produce forecasts.

3. **Plot Display Issues**: All plots are saved as PNG files to avoid GUI dependencies. Check the `dashboards/` folder for outputs.

4. **Module Not Found**: Ensure the virtual environment is activated and dependencies are installed via `pip install -r requirerments.txt`.

---

## 📄 License

This project is a demonstration/educational repository for game analytics workflows.

---

## 🤝 Contributing

For questions or improvements, please open an issue or submit a pull request.

---

**Last Updated**: 2024
