"""Basic exploratory data analysis: trends, correlations, distributions."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from . import config as C
from .plotting import CONTINENT_ORDER, CONTINENT_PALETTE, save


def run(df: pd.DataFrame) -> dict:
    figs, stats = {}, {}

    # Summary statistics of the main weather variables
    stats["summary"] = df[C.WEATHER_COLS].describe().round(2).T.to_dict(orient="index")

    # 1. Temperature distribution (overall and by continent)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    sns.histplot(df[C.TARGET], bins=60, kde=True, ax=axes[0], color="#d9534f")
    axes[0].set(title="Distribution of temperature", xlabel="Temperature (°C)")
    sns.boxplot(data=df, x="continent", y=C.TARGET, order=CONTINENT_ORDER,
                hue="continent", palette=CONTINENT_PALETTE, ax=axes[1], fliersize=1)
    axes[1].set(title="Temperature by continent", xlabel="", ylabel="Temperature (°C)")
    axes[1].tick_params(axis="x", rotation=20)
    figs["temperature_distribution"] = save(fig, "01_temperature_distribution")

    # 2. Daily global trend of temperature and precipitation
    daily = df.groupby("date").agg(temp=(C.TARGET, "mean"), precip=("precip_mm", "mean"),
                                   n_cities=("location_name", "nunique"))
    daily["temp"] = daily_global_series(df).reindex(daily.index)
    daily["temp_30d"] = daily["temp"].rolling(30, center=True, min_periods=10).mean()
    daily["precip_30d"] = daily["precip"].rolling(30, center=True, min_periods=10).mean()
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    axes[0].plot(daily.index, daily["temp"], color="#f0ad4e", lw=0.8, label="Daily mean")
    axes[0].plot(daily.index, daily["temp_30d"], color="#d9534f", lw=2, label="30-day rolling mean")
    axes[0].set(title="Global mean temperature over time (fixed panel of cities reporting every day)", ylabel="°C")
    axes[0].legend()
    axes[1].plot(daily.index, daily["precip"], color="#5bc0de", lw=0.8, label="Daily mean")
    axes[1].plot(daily.index, daily["precip_30d"], color="#0275d8", lw=2, label="30-day rolling mean")
    axes[1].set(title="Global mean precipitation over time", ylabel="mm")
    axes[1].legend()
    figs["global_trend"] = save(fig, "02_global_temperature_precipitation_trend")

    # 3. Hemisphere seasonality
    hemi = df.groupby(["date", "hemisphere"])[C.TARGET].mean().unstack().rolling(7, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(14, 4))
    hemi.plot(ax=ax, color={"Northern": "#d9534f", "Southern": "#0275d8"})
    ax.set(title="Opposite seasonal cycles: hemisphere mean temperature (7-day smoothed)",
           ylabel="°C", xlabel="")
    figs["hemisphere"] = save(fig, "03_hemisphere_seasonality")

    # 4. Precipitation patterns
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    monthly = df.groupby(["month", "continent"])["precip_mm"].mean().unstack()[CONTINENT_ORDER]
    monthly.plot(ax=axes[0], marker="o", color=[CONTINENT_PALETTE[c] for c in CONTINENT_ORDER])
    axes[0].set(title="Mean daily precipitation by month", xlabel="Month", ylabel="mm")
    rainy = (df["precip_mm"] > 0).groupby(df["continent"]).mean().reindex(CONTINENT_ORDER) * 100
    rainy.plot.bar(ax=axes[1], color=[CONTINENT_PALETTE[c] for c in CONTINENT_ORDER])
    axes[1].set(title="Share of observations with rain", ylabel="% of days", xlabel="")
    axes[1].tick_params(axis="x", rotation=20)
    figs["precipitation"] = save(fig, "04_precipitation_patterns")
    stats["rainy_share_pct"] = rainy.round(1).to_dict()

    # 5. Correlation matrix
    corr = df[C.WEATHER_COLS + ["abs_latitude"]].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, cbar_kws={"shrink": 0.7})
    ax.set_title("Correlation between weather variables")
    figs["correlation"] = save(fig, "05_weather_correlation")
    tc = corr[C.TARGET].drop(C.TARGET).sort_values()
    stats["temperature_correlations"] = tc.round(3).to_dict()

    # 6. Temperature vs latitude
    city = df.groupby("location_name").agg(lat=("latitude", "first"), temp=(C.TARGET, "mean"),
                                           continent=("continent", "first"))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.scatterplot(data=city, x="lat", y="temp", hue="continent", hue_order=CONTINENT_ORDER,
                    palette=CONTINENT_PALETTE, ax=ax, s=35)
    ax.set(title="Average city temperature vs latitude", xlabel="Latitude", ylabel="Mean temperature (°C)")
    figs["temp_vs_latitude"] = save(fig, "06_temperature_vs_latitude")

    stats["n_cities_per_day_median"] = float(daily["n_cities"].median())
    stats["global_mean_temp"] = round(float(df[C.TARGET].mean()), 2)
    stats["hottest_month_north"] = int(df[df.hemisphere == "Northern"].groupby("month")[C.TARGET].mean().idxmax())
    stats["hottest_month_south"] = int(df[df.hemisphere == "Southern"].groupby("month")[C.TARGET].mean().idxmax())
    return {"figures": figs, "stats": stats}


def daily_global_series(df: pd.DataFrame) -> pd.Series:
    """Global mean temperature per day over a fixed panel of cities.

    Using only cities present on (almost) every day avoids artificial jumps
    when the set of reporting cities changes.
    """
    coverage = df.groupby("location_name")["date"].nunique()
    stable = coverage[coverage >= coverage.max() * 0.95].index
    panel = df[df.location_name.isin(stable)]
    s = panel.groupby("date")[C.TARGET].mean()
    # days where the feed only delivered part of the panel are not comparable
    n = panel.groupby("date")["location_name"].nunique()
    s[n < 0.9 * len(stable)] = float("nan")
    s = s.asfreq("D").interpolate()
    s.name = "global_mean_temp"
    return s

