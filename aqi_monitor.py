"""Air Quality Index (AQI) Monitor using pandas, matplotlib, and seaborn."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# US EPA AQI categories: (low, high, label, hex_color)
AQI_CATEGORIES: list[tuple[int, int, str, str]] = [
    (0, 50, "Good", "#00E400"),
    (51, 100, "Moderate", "#FFFF00"),
    (101, 150, "Unhealthy for Sensitive Groups", "#FF7E00"),
    (151, 200, "Unhealthy", "#FF0000"),
    (201, 300, "Very Unhealthy", "#8F3F97"),
    (301, 500, "Hazardous", "#7E0023"),
]

# US EPA concentration breakpoints: (C_low, C_high, I_low, I_high)
# Units: pm25 (ug/m3), pm10 (ug/m3), o3 (ppb), co (ppm), so2 (ppb), no2 (ppb)
POLLUTANT_BREAKPOINTS: dict[str, list[tuple[float, float, int, int]]] = {
    "pm25": [
        (0.0, 12.0, 0, 50),
        (12.1, 35.4, 51, 100),
        (35.5, 55.4, 101, 150),
        (55.5, 150.4, 151, 200),
        (150.5, 250.4, 201, 300),
        (250.5, 500.4, 301, 500),
    ],
    "pm10": [
        (0, 54, 0, 50),
        (55, 154, 51, 100),
        (155, 254, 101, 150),
        (255, 354, 151, 200),
        (355, 424, 201, 300),
        (425, 604, 301, 500),
    ],
    "o3": [
        (0, 54, 0, 50),
        (55, 70, 51, 100),
        (71, 85, 101, 150),
        (86, 105, 151, 200),
        (106, 200, 201, 300),
        (201, 604, 301, 500),
    ],
    "co": [
        (0.0, 4.4, 0, 50),
        (4.5, 9.4, 51, 100),
        (9.5, 12.4, 101, 150),
        (12.5, 15.4, 151, 200),
        (15.5, 30.4, 201, 300),
        (30.5, 50.4, 301, 500),
    ],
    "so2": [
        (0, 35, 0, 50),
        (36, 75, 51, 100),
        (76, 185, 101, 150),
        (186, 304, 151, 200),
        (305, 604, 201, 300),
        (605, 1004, 301, 500),
    ],
    "no2": [
        (0, 53, 0, 50),
        (54, 100, 51, 100),
        (101, 360, 101, 150),
        (361, 649, 151, 200),
        (650, 1249, 201, 300),
        (1250, 2049, 301, 500),
    ],
}

POLLUTANT_LABELS: dict[str, str] = {
    "pm25": "PM2.5 (ug/m3)",
    "pm10": "PM10 (ug/m3)",
    "o3": "O3 (ppb)",
    "co": "CO (ppm)",
    "so2": "SO2 (ppb)",
    "no2": "NO2 (ppb)",
}


def calculate_sub_index(concentration: float, pollutant: str) -> float:
    """Compute the US EPA sub-index for a single pollutant concentration."""
    if pd.isna(concentration) or concentration < 0:
        return np.nan

    breakpoints = POLLUTANT_BREAKPOINTS[pollutant]
    for c_low, c_high, i_low, i_high in breakpoints:
        if c_low <= concentration <= c_high:
            return round(((i_high - i_low) / (c_high - c_low)) * (concentration - c_low) + i_low)

    # Cap at 500 if concentration exceeds highest defined breakpoint
    return 500.0 if concentration > breakpoints[-1][1] else np.nan


def categorize_aqi(aqi_value: float) -> str:
    """Map numeric AQI value to its EPA category label."""
    if pd.isna(aqi_value):
        return "Unknown"
    for low, high, label, _ in AQI_CATEGORIES:
        if low <= aqi_value <= high:
            return label
    return "Hazardous" if aqi_value > 500 else "Unknown"


def generate_sample_data(days: int = 90, seed: int = 42) -> pd.DataFrame:
    """Generate realistic multi-city daily air quality measurements."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=days, freq="D")

    # City baseline profiles: (pm25_mean, pm10_mean, no2_mean, o3_mean, so2_mean, co_mean, volatility)
    city_profiles: dict[str, tuple[float, float, float, float, float, float, float]] = {
        "Delhi": (95.0, 175.0, 62.0, 48.0, 22.0, 2.4, 0.35),
        "Mumbai": (42.0, 88.0, 38.0, 42.0, 14.0, 1.3, 0.25),
        "Bengaluru": (26.0, 56.0, 28.0, 38.0, 9.0, 0.9, 0.22),
        "London": (14.0, 28.0, 32.0, 35.0, 6.0, 0.6, 0.20),
        "New York": (18.0, 34.0, 30.0, 44.0, 7.0, 0.7, 0.22),
    }

    records: list[dict[str, object]] = []
    t = np.linspace(0, 2 * np.pi, days)

    for city, (pm25_b, pm10_b, no2_b, o3_b, so2_b, co_b, vol) in city_profiles.items():
        # Shared weather/inversion factor so pollutants correlate realistically
        weather_wave = 1.0 + 0.25 * np.sin(t + rng.uniform(0, np.pi))
        shared_noise = rng.normal(1.0, vol, size=days)
        factor = np.clip(weather_wave * shared_noise, 0.35, 2.6)

        for idx, date in enumerate(dates):
            weekend_dip = 0.88 if date.day_of_week >= 5 else 1.0
            f = factor[idx] * weekend_dip
            records.append(
                {
                    "date": date,
                    "city": city,
                    "pm25": round(max(2.0, pm25_b * f + rng.normal(0, 4.0)), 1),
                    "pm10": round(max(5.0, pm10_b * f + rng.normal(0, 8.0)), 1),
                    "no2": round(max(3.0, no2_b * f + rng.normal(0, 4.0)), 1),
                    "o3": round(max(8.0, o3_b * (2.0 - weekend_dip) * rng.uniform(0.8, 1.25)), 1),
                    "so2": round(max(1.0, so2_b * f + rng.normal(0, 2.0)), 1),
                    "co": round(max(0.1, co_b * f + rng.normal(0, 0.15)), 2),
                }
            )

    return pd.DataFrame(records)


def load_and_prepare_data(csv_path: Path | None, days: int, cities: Iterable[str] | None) -> pd.DataFrame:
    """Load CSV data or generate sample data, then compute AQI metrics."""
    if csv_path is not None:
        df = pd.read_csv(csv_path)
        df.columns = [col.strip().lower() for col in df.columns]
        if "date" not in df.columns or "city" not in df.columns:
            raise ValueError("Input CSV must contain at least 'date' and 'city' columns.")
        df["date"] = pd.to_datetime(df["date"])
    else:
        df = generate_sample_data(days=days)

    if cities:
        wanted = {c.strip().lower() for c in cities}
        df = df[df["city"].str.lower().isin(wanted)].copy()
        if df.empty:
            raise ValueError(f"No rows matched requested cities: {', '.join(cities)}")

    available_pollutants = [p for p in POLLUTANT_BREAKPOINTS if p in df.columns]
    if not available_pollutants:
        raise ValueError(
            f"Input data must include at least one pollutant column: {', '.join(POLLUTANT_BREAKPOINTS)}"
        )

    sub_index_cols: list[str] = []
    for pollutant in available_pollutants:
        col_name = f"{pollutant}_aqi"
        df[col_name] = df[pollutant].apply(lambda val: calculate_sub_index(val, pollutant))
        sub_index_cols.append(col_name)

    if "aqi" not in df.columns:
        df["aqi"] = df[sub_index_cols].max(axis=1)

    df["dominant_pollutant"] = (
        df[sub_index_cols]
        .idxmax(axis=1)
        .str.replace("_aqi", "", regex=False)
        .str.upper()
    )
    df["category"] = df["aqi"].apply(categorize_aqi)
    df = df.sort_values(["city", "date"]).reset_index(drop=True)
    df["aqi_7d_avg"] = df.groupby("city")["aqi"].transform(lambda s: s.rolling(7, min_periods=1).mean())
    return df


def summarize_by_city(df: pd.DataFrame) -> pd.DataFrame:
    """Build per-city AQI summary statistics using pandas."""
    summary = (
        df.groupby("city", as_index=False)
        .agg(
            days_recorded=("date", "count"),
            mean_aqi=("aqi", "mean"),
            median_aqi=("aqi", "median"),
            max_aqi=("aqi", "max"),
            min_aqi=("aqi", "min"),
            latest_aqi=("aqi", "last"),
            unhealthy_days=("aqi", lambda s: int((s > 100).sum())),
            top_pollutant=("dominant_pollutant", lambda s: s.mode().iloc[0]),
        )
        .sort_values("mean_aqi", ascending=False)
        .reset_index(drop=True)
    )
    summary["mean_aqi"] = summary["mean_aqi"].round(1)
    summary["median_aqi"] = summary["median_aqi"].round(1)
    summary["latest_category"] = summary["latest_aqi"].apply(categorize_aqi)
    return summary


def plot_dashboard(df: pd.DataFrame, output_path: Path, show: bool = False) -> None:
    """Create a 4-panel AQI monitoring dashboard with matplotlib and seaborn."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle("Air Quality Index (AQI) Monitor Dashboard", fontsize=16, fontweight="bold", y=0.98)

    # 1. Time-series 7-day rolling AQI with EPA category bands
    ax_ts = axes[0, 0]
    y_max = max(220, float(df["aqi_7d_avg"].max()) * 1.15)
    for low, high, label, color in AQI_CATEGORIES:
        if low < y_max:
            ax_ts.axhspan(low, min(high, y_max), color=color, alpha=0.10)

    sns.lineplot(
        data=df,
        x="date",
        y="aqi_7d_avg",
        hue="city",
        linewidth=2.2,
        ax=ax_ts,
    )
    ax_ts.set_title("7-Day Rolling Average AQI by City", fontweight="bold")
    ax_ts.set_xlabel("Date")
    ax_ts.set_ylabel("AQI (7-Day Rolling Mean)")
    ax_ts.set_ylim(0, y_max)
    ax_ts.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax_ts.tick_params(axis="x", rotation=25)
    ax_ts.legend(title="City", loc="upper right", frameon=True)

    # 2. AQI distribution by city
    ax_box = axes[0, 1]
    city_order = df.groupby("city")["aqi"].median().sort_values(ascending=False).index
    sns.boxplot(
        data=df,
        x="city",
        y="aqi",
        order=city_order,
        hue="city",
        palette="Set2",
        legend=False,
        showfliers=False,
        ax=ax_box,
    )
    sns.stripplot(
        data=df,
        x="city",
        y="aqi",
        order=city_order,
        color="#222222",
        alpha=0.35,
        size=3.5,
        ax=ax_box,
    )
    ax_box.axhline(100, color="#FF7E00", linestyle="--", linewidth=1.2, label="Moderate / USG Threshold (100)")
    ax_box.set_title("Daily AQI Distribution by City", fontweight="bold")
    ax_box.set_xlabel("City")
    ax_box.set_ylabel("Daily AQI")
    ax_box.legend(loc="upper right")

    # 3. Pollutant correlation heatmap
    ax_heat = axes[1, 0]
    corr_cols = [c for c in ["aqi", "pm25", "pm10", "no2", "o3", "so2", "co"] if c in df.columns]
    corr_matrix = df[corr_cols].corr()
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdYlBu_r",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax_heat,
    )
    ax_heat.set_title("Pollutant & AQI Correlation Matrix", fontweight="bold")

    # 4. Stacked bar chart of AQI categories per city
    ax_cat = axes[1, 1]
    cat_order = [label for _, _, label, _ in AQI_CATEGORIES]
    cat_colors = {label: color for _, _, label, color in AQI_CATEGORIES}
    counts = pd.crosstab(df["city"], df["category"]).reindex(columns=cat_order, fill_value=0)
    counts = counts.loc[city_order]
    counts.plot(
        kind="bar",
        stacked=True,
        color=[cat_colors[c] for c in counts.columns],
        edgecolor="#333333",
        linewidth=0.5,
        ax=ax_cat,
    )
    ax_cat.set_title("Days by AQI Category", fontweight="bold")
    ax_cat.set_xlabel("City")
    ax_cat.set_ylabel("Number of Days")
    ax_cat.tick_params(axis="x", rotation=0)
    ax_cat.legend(title="Category", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_pollutant_comparison(df: pd.DataFrame, output_path: Path, show: bool = False) -> None:
    """Plot average pollutant levels across cities."""
    pollutants = [p for p in ["pm25", "pm10", "no2", "o3"] if p in df.columns]
    if not pollutants:
        return

    sns.set_theme(style="whitegrid", context="notebook")
    cols = 2
    rows = (len(pollutants) + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(14, 5 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    fig.suptitle("Mean Pollutant Concentrations by City", fontsize=15, fontweight="bold", y=0.98)

    for idx, pollutant in enumerate(pollutants):
        ax = axes_flat[idx]
        city_means = df.groupby("city", as_index=False)[pollutant].mean().sort_values(pollutant, ascending=False)
        sns.barplot(
            data=city_means,
            x="city",
            y=pollutant,
            hue="city",
            palette="viridis",
            legend=False,
            ax=ax,
        )
        ax.set_title(POLLUTANT_LABELS.get(pollutant, pollutant.upper()), fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Mean Concentration")

    for idx in range(len(pollutants), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Air Quality Index (AQI) Monitor")
    parser.add_argument("--csv", type=Path, default=None, help="Optional CSV file with date, city, and pollutant columns")
    parser.add_argument("--days", type=int, default=90, help="Days of sample data to generate when --csv is omitted")
    parser.add_argument("--cities", nargs="+", default=None, help="Filter to specific city names")
    parser.add_argument("--output-dir", type=Path, default=Path("output"), help="Directory for charts and summary CSV")
    parser.add_argument("--show", action="store_true", help="Display charts interactively in addition to saving PNGs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_prepare_data(args.csv, days=args.days, cities=args.cities)
    summary = summarize_by_city(df)

    summary_path = args.output_dir / "city_summary.csv"
    data_path = args.output_dir / "processed_aqi_data.csv"
    dashboard_path = args.output_dir / "aqi_dashboard.png"
    pollutants_path = args.output_dir / "pollutant_comparison.png"

    summary.to_csv(summary_path, index=False)
    df.to_csv(data_path, index=False)
    plot_dashboard(df, dashboard_path, show=args.show)
    plot_pollutant_comparison(df, pollutants_path, show=args.show)

    print("\n=== Air Quality Index (AQI) Summary ===")
    print(summary.to_string(index=False))
    print(f"\nSaved outputs to: {args.output_dir.resolve()}")
    print(f"- {dashboard_path.name}")
    print(f"- {pollutants_path.name}")
    print(f"- {summary_path.name}")
    print(f"- {data_path.name}")


if __name__ == "__main__":
    main()
