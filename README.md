# Troy, MI Weather Trend Predictor (Mock Data + scikit-learn)
This project generates synthetic daily weather data for Troy, Michigan and trains a scikit-learn model to predict weather trends.

## What it predicts
- `avg_temp_c` (daily average temperature in °C)
- `precip_mm` (daily precipitation in mm)

## Project structure
- `src/weather_trend_predictor.py`: data generation, model training, evaluation, and forecasting
- `outputs/`: generated history CSV, trained model, metrics JSON, and 60-day forecast CSV

## Setup
1. Create and activate a virtual environment:
   - `python3 -m venv .venv`
   - `source .venv/bin/activate`
2. Install dependencies:
   - `pip install -r requirements.txt`

## Run
- `python src/weather_trend_predictor.py`

## Visualize results
- `python src/visualize_weather_results.py`
- Charts are saved to `outputs/plots/model_metrics.png` and `outputs/plots/forecast_trends.png`

## Outputs
After running, you will get:
- `outputs/mock_troy_weather_history.csv`
- `outputs/weather_trend_model.joblib`
- `outputs/model_metrics.json`
- `outputs/troy_60_day_forecast.csv`
