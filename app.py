"""Simple Flask web application for the Air Quality Index (AQI) Monitor."""

from __future__ import annotations

import io
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Use non-GUI backend for web server rendering

from flask import Flask, jsonify, render_template, request, send_from_directory
import pandas as pd

from aqi_monitor import (
    AQI_CATEGORIES,
    POLLUTANT_BREAKPOINTS,
    POLLUTANT_LABELS,
    calculate_sub_index,
    categorize_aqi,
    load_and_prepare_data,
    plot_dashboard,
    plot_pollutant_comparison,
    summarize_by_city,
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
UPLOAD_DIR = BASE_DIR / "uploads"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB CSV limit


def get_category_color(category: str) -> str:
    """Return the EPA hex color for a given AQI category label."""
    for _, _, label, color in AQI_CATEGORIES:
        if label == category:
            return color
    return "#64748b"


def run_pipeline(csv_path: Path | None = None, days: int = 90, cities: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run AQI data processing and regenerate dashboard charts."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_and_prepare_data(csv_path=csv_path, days=days, cities=cities)
    summary = summarize_by_city(df)
    summary["category_color"] = summary["latest_category"].apply(get_category_color)

    plot_dashboard(df, OUTPUT_DIR / "aqi_dashboard.png", show=False)
    plot_pollutant_comparison(df, OUTPUT_DIR / "pollutant_comparison.png", show=False)
    summary.to_csv(OUTPUT_DIR / "city_summary.csv", index=False)
    return df, summary


@app.route("/", methods=["GET"])
def index():
    """Render the main AQI monitor web dashboard."""
    _, summary = run_pipeline(days=90)
    return render_template(
        "index.html",
        summary=summary.to_dict(orient="records"),
        pollutants=POLLUTANT_LABELS,
        categories=AQI_CATEGORIES,
        days=90,
        cities_input="",
        error=None,
        cache_bust=int(time.time()),
        data_source="Built-in 90-day sample dataset",
    )


@app.route("/analyze", methods=["POST"])
def analyze():
    """Handle CSV upload or filter updates and re-render the dashboard."""
    days = request.form.get("days", default=90, type=int) or 90
    days = max(7, min(days, 365))
    cities_raw = request.form.get("cities", "").strip()
    cities = [c.strip() for c in cities_raw.split(",") if c.strip()] or None

    uploaded_file = request.files.get("csv_file")
    csv_path: Path | None = None
    data_source = f"Sample dataset ({days} days)"

    try:
        if uploaded_file and uploaded_file.filename:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            csv_path = UPLOAD_DIR / "uploaded_aqi.csv"
            uploaded_file.save(csv_path)
            data_source = f"Uploaded CSV: {uploaded_file.filename}"

        _, summary = run_pipeline(csv_path=csv_path, days=days, cities=cities)
        error = None
    except Exception as exc:
        _, summary = run_pipeline(days=90)
        error = str(exc)
        data_source = "Built-in 90-day sample dataset (fallback)"

    return render_template(
        "index.html",
        summary=summary.to_dict(orient="records"),
        pollutants=POLLUTANT_LABELS,
        categories=AQI_CATEGORIES,
        days=days,
        cities_input=cities_raw,
        error=error,
        cache_bust=int(time.time()),
        data_source=data_source,
    )


@app.route("/api/calculate", methods=["POST"])
def api_calculate():
    """Calculate EPA AQI, dominant pollutant, and category from JSON pollutant values."""
    payload = request.get_json(silent=True) or {}
    sub_indices: dict[str, float] = {}

    for pollutant in POLLUTANT_BREAKPOINTS:
        raw_val = payload.get(pollutant)
        if raw_val is None or raw_val == "":
            continue
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            return jsonify({"error": f"Invalid numeric value for {pollutant}"}), 400
        if val < 0:
            return jsonify({"error": f"{pollutant} concentration cannot be negative"}), 400

        sub = calculate_sub_index(val, pollutant)
        if not pd.isna(sub):
            sub_indices[pollutant] = float(sub)

    if not sub_indices:
        return jsonify({"error": "Enter at least one valid pollutant concentration."}), 400

    dominant = max(sub_indices, key=sub_indices.get)
    overall_aqi = int(round(sub_indices[dominant]))
    category = categorize_aqi(overall_aqi)

    return jsonify(
        {
            "aqi": overall_aqi,
            "dominant_pollutant": dominant.upper(),
            "category": category,
            "color": get_category_color(category),
            "sub_indices": {k.upper(): int(round(v)) for k, v in sub_indices.items()},
        }
    )


@app.route("/charts/<path:filename>")
def serve_chart(filename: str):
    """Serve generated PNG charts from the output directory."""
    return send_from_directory(OUTPUT_DIR, filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
