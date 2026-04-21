"""Train a weather trend prediction model for Troy, MI using synthetic data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

FEATURE_COLUMNS = [
    "year",
    "month",
    "day_of_year",
    "sin_day",
    "cos_day",
    "humidity_pct",
    "wind_kph",
]
TARGET_COLUMNS = ["avg_temp_c", "precip_mm"]


@dataclass
class TrainingArtifacts:
    metrics: dict
    model_path: Path
    history_path: Path
    forecast_path: Path
    metrics_path: Path


def _seasonal_vectors(day_of_year: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    radians = 2 * np.pi * (day_of_year / 365.25)
    return np.sin(radians), np.cos(radians)


def generate_mock_weather_data(
    start_date: str = "2018-01-01",
    end_date: str = "2025-12-31",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate daily mock weather data with realistic seasonality for Troy, MI."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, end=end_date, freq="D")

    day_of_year = dates.dayofyear.to_numpy()
    month = dates.month.to_numpy()
    year = dates.year.to_numpy()
    year_offset = year - year.min()
    sin_day, cos_day = _seasonal_vectors(day_of_year)

    humidity = np.clip(65 - 14 * sin_day + rng.normal(0, 6, size=len(dates)), 25, 100)
    wind_kph = np.clip(16 + 4 * cos_day + rng.normal(0, 2, size=len(dates)), 2, 45)

    avg_temp_c = (
        10
        + 16 * sin_day
        + 0.08 * year_offset
        + 0.03 * (humidity - 60)
        - 0.2 * (wind_kph - 16)
        + rng.normal(0, 2.4, size=len(dates))
    )

    precip_mm = np.clip(
        2.5
        + 2.2 * np.maximum(0, cos_day)
        + 0.015 * (humidity - 60)
        + rng.normal(0, 0.8, size=len(dates)),
        0,
        25,
    )

    return pd.DataFrame(
        {
            "date": dates,
            "year": year,
            "month": month,
            "day_of_year": day_of_year,
            "sin_day": sin_day,
            "cos_day": cos_day,
            "humidity_pct": humidity,
            "wind_kph": wind_kph,
            "avg_temp_c": avg_temp_c,
            "precip_mm": precip_mm,
        }
    )


def build_future_features(last_date: pd.Timestamp, periods: int = 60) -> pd.DataFrame:
    """Create calendar and expected-weather features for future dates."""
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=periods, freq="D")
    day_of_year = future_dates.dayofyear.to_numpy()
    month = future_dates.month.to_numpy()
    year = future_dates.year.to_numpy()
    sin_day, cos_day = _seasonal_vectors(day_of_year)

    # Use seasonal baselines for exogenous future features.
    humidity_pct = np.clip(65 - 14 * sin_day, 25, 100)
    wind_kph = np.clip(16 + 4 * cos_day, 2, 45)

    return pd.DataFrame(
        {
            "date": future_dates,
            "year": year,
            "month": month,
            "day_of_year": day_of_year,
            "sin_day": sin_day,
            "cos_day": cos_day,
            "humidity_pct": humidity_pct,
            "wind_kph": wind_kph,
        }
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return regression metrics for each weather target."""
    metrics: dict[str, dict[str, float]] = {}
    for idx, target in enumerate(TARGET_COLUMNS):
        true_values = y_true[:, idx]
        pred_values = y_pred[:, idx]
        rmse = float(np.sqrt(mean_squared_error(true_values, pred_values)))
        metrics[target] = {
            "mae": float(mean_absolute_error(true_values, pred_values)),
            "rmse": rmse,
            "r2": float(r2_score(true_values, pred_values)),
        }
    return metrics


def train_weather_model() -> TrainingArtifacts:
    """Train model, evaluate results, and save artifacts."""
    OUTPUTS_DIR.mkdir(exist_ok=True)

    history_df = generate_mock_weather_data()
    history_path = OUTPUTS_DIR / "mock_troy_weather_history.csv"
    history_df.to_csv(history_path, index=False)

    split_index = int(len(history_df) * 0.8)
    train_df = history_df.iloc[:split_index]
    test_df = history_df.iloc[split_index:]

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMNS]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMNS].to_numpy()

    model = RandomForestRegressor(
        n_estimators=400,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    test_predictions = model.predict(X_test)
    metrics = evaluate_predictions(y_test, test_predictions)

    future_df = build_future_features(history_df["date"].max(), periods=60)
    forecast_values = model.predict(future_df[FEATURE_COLUMNS])
    forecast_df = future_df[["date"]].copy()
    forecast_df["pred_avg_temp_c"] = forecast_values[:, 0]
    forecast_df["pred_precip_mm"] = forecast_values[:, 1]

    forecast_path = OUTPUTS_DIR / "troy_60_day_forecast.csv"
    forecast_df.to_csv(forecast_path, index=False)

    model_path = OUTPUTS_DIR / "weather_trend_model.joblib"
    joblib.dump(model, model_path)

    metrics_path = OUTPUTS_DIR / "model_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return TrainingArtifacts(
        metrics=metrics,
        model_path=model_path,
        history_path=history_path,
        forecast_path=forecast_path,
        metrics_path=metrics_path,
    )


def main() -> None:
    artifacts = train_weather_model()
    print("Model training complete for Troy, MI weather trends.")
    print(f"Historical data: {artifacts.history_path}")
    print(f"Model file: {artifacts.model_path}")
    print(f"Forecast file: {artifacts.forecast_path}")
    print(f"Metrics file: {artifacts.metrics_path}")
    print("\nEvaluation metrics:")
    print(json.dumps(artifacts.metrics, indent=2))


if __name__ == "__main__":
    main()
