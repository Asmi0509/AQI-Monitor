# Air Quality Index (AQI) Monitor

An AQI monitoring and visualization tool built with **pandas**, **matplotlib**, and **seaborn**.

## Features
- **US EPA AQI Calculation**: Computes pollutant sub-indices (`pm25`, `pm10`, `o3`, `co`, `so2`, `no2`), overall AQI, dominant pollutant, and EPA AQI category.
- **Pandas Analytics**: 7-day rolling averages, per-city summary stats (mean, median, min, max, unhealthy day counts), and CSV exports.
- **Visualizations**:
  - `aqi_dashboard.png`: 4-panel dashboard (7-day rolling AQI trend with EPA bands, city distribution boxplot, pollutant correlation heatmap, and stacked AQI category bar chart).
  - `pollutant_comparison.png`: Mean pollutant concentrations across cities.

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run with built-in sample data (90 days, 5 cities)
python aqi_monitor.py

# Run with your own CSV
python aqi_monitor.py --csv your_data.csv --show

# Run the web dashboard (http://127.0.0.1:5000)
python app.py
```

## Expected CSV Format
Your CSV should include `date`, `city`, and at least one pollutant column (`pm25`, `pm10`, `no2`, `o3`, `so2`, `co`).
