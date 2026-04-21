"""Create matplotlib visualizations for model metrics and forecast trends."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
METRICS_PATH = OUTPUTS_DIR / "model_metrics.json"
FORECAST_PATH = OUTPUTS_DIR / "troy_60_day_forecast.csv"


def load_inputs() -> tuple[dict, pd.DataFrame]:
    if not METRICS_PATH.exists() or not FORECAST_PATH.exists():
        raise FileNotFoundError(
            "Required files are missing. Run `python src/weather_trend_predictor.py` first."
        )

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    forecast_df = pd.read_csv(FORECAST_PATH, parse_dates=["date"])
    return metrics, forecast_df


def plot_model_metrics(metrics: dict) -> Path:
    targets = list(metrics.keys())
    mae_values = [metrics[target]["mae"] for target in targets]
    rmse_values = [metrics[target]["rmse"] for target in targets]
    r2_values = [metrics[target]["r2"] for target in targets]

    x = np.arange(len(targets))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].bar(x - width / 2, mae_values, width, label="MAE", color="#5DA5DA")
    axes[0].bar(x + width / 2, rmse_values, width, label="RMSE", color="#FAA43A")
    axes[0].set_title("Prediction Error by Target")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(targets, rotation=15)
    axes[0].set_ylabel("Error")
    axes[0].legend()

    axes[1].bar(x, r2_values, width=0.5, color="#60BD68")
    axes[1].set_title("R² Score by Target")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(targets, rotation=15)
    axes[1].set_ylabel("R²")
    axes[1].set_ylim(0, 1.05)

    fig.suptitle("Troy, MI Weather Model Metrics", fontsize=14)
    fig.tight_layout()

    metrics_plot_path = PLOTS_DIR / "model_metrics.png"
    fig.savefig(metrics_plot_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return metrics_plot_path


def plot_forecast_trends(forecast_df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(
        forecast_df["date"],
        forecast_df["pred_avg_temp_c"],
        color="#4E79A7",
        linewidth=2,
    )
    axes[0].set_title("Predicted Average Temperature (°C)")
    axes[0].set_ylabel("°C")
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        forecast_df["date"],
        forecast_df["pred_precip_mm"],
        color="#59A14F",
        linewidth=2,
    )
    axes[1].set_title("Predicted Precipitation (mm)")
    axes[1].set_ylabel("mm")
    axes[1].set_xlabel("Date")
    axes[1].grid(alpha=0.3)

    fig.suptitle("Troy, MI 60-Day Weather Forecast Trends", fontsize=14)
    fig.tight_layout()

    forecast_plot_path = PLOTS_DIR / "forecast_trends.png"
    fig.savefig(forecast_plot_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return forecast_plot_path


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics, forecast_df = load_inputs()

    metrics_plot = plot_model_metrics(metrics)
    forecast_plot = plot_forecast_trends(forecast_df)

    print(f"Saved metrics visualization: {metrics_plot}")
    print(f"Saved forecast visualization: {forecast_plot}")


if __name__ == "__main__":
    main()
