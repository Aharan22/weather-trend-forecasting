"""Advanced analyses: anomaly detection, climate, air quality,
feature importance, spatial and geographical patterns."""
from __future__ import annotations

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.collections import PolyCollection
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance

from . import config as cfg
from .data_cleaning import normalize
from .plotting import CONTINENT_ORDER, CONTINENT_PALETTE, draw_basemap, save, world_polygons

AQ_SHORT = {
    "air_quality_Carbon_Monoxide": "CO", "air_quality_Ozone": "O3",
    "air_quality_Nitrogen_dioxide": "NO2", "air_quality_Sulphur_dioxide": "SO2",
    "air_quality_PM2.5": "PM2.5", "air_quality_PM10": "PM10",
}


# --------------------------------------------------------------------------- anomaly detection
def _robust_z(d: pd.DataFrame, col: str = "temperature_celsius"):
    """Deviation from the city's own 31-day centred rolling median, scaled by
    the city's median absolute deviation (MAD). Expects d sorted by city, date."""
    roll = d.groupby("location_name")[col].transform(
        lambda s: s.rolling(31, center=True, min_periods=10).median())
    resid = d[col] - roll
    mad = resid.groupby(d["location_name"]).transform(lambda s: (s - s.median()).abs().median())
    # floor the MAD at 1 °C so very stable tropical cities are not over-flagged
    return 0.6745 * resid / mad.clip(lower=1.0), roll


def evaluate_detectors(df: pd.DataFrame, feats: list[str], n_inject: int = 500) -> dict:
    """The data has no anomaly labels, so precision/recall can't be measured
    directly. Instead we inject known synthetic anomalies (temperature
    shifted by ±6 to ±15 °C on random city-days) into a copy and check how
    many each detector finds (recall) and how many of its flags are injected
    ones (precision). Precision is a lower bound: some 'false' flags are real
    anomalies that were already in the data."""
    rng = np.random.default_rng(cfg.RANDOM_STATE)
    d = df.sort_values(["location_name", "date"]).copy()
    idx = rng.choice(d.index.values, size=n_inject, replace=False)
    shift = rng.uniform(6, 15, n_inject) * rng.choice([-1, 1], n_inject)
    d.loc[idx, "temperature_celsius"] += shift
    truth = d.index.isin(idx)

    z, _ = normalize(d, feats)
    iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=cfg.RANDOM_STATE, n_jobs=-1)
    flags = {"Isolation Forest": iso.fit_predict(z) == -1,
             "Robust z-score (|z|>3.5)": (_robust_z(d)[0].abs() > 3.5).values}
    res = {}
    for name, f in flags.items():
        tp = int((f & truth).sum())
        prec, rec = tp / max(f.sum(), 1), tp / n_inject
        res[name] = {"precision": round(prec, 3), "recall": round(rec, 3),
                     "F1": round(2 * prec * rec / max(prec + rec, 1e-9), 3), "flags": int(f.sum())}
    # recall by size of the injected shift
    by_size = {}
    zf = flags["Robust z-score (|z|>3.5)"]
    for lo, hi in [(6, 9), (9, 12), (12, 15)]:
        sel = d.index.isin(idx[(np.abs(shift) >= lo) & (np.abs(shift) < hi)])
        by_size[f"{lo}-{hi} °C"] = round(float((zf & sel).sum() / sel.sum()), 3)
    res["robust_z_recall_by_shift_size"] = by_size
    res["n_injected"] = n_inject
    return res


def anomalies(df: pd.DataFrame) -> dict:
    out, figs = {}, {}
    feats = ["temperature_celsius", "humidity", "pressure_mb", "precip_mm", "wind_kph",
             "cloud", "visibility_km", "uv_index"]

    # (a) Multivariate: Isolation Forest on z-scored weather features
    z, _ = normalize(df, feats)
    iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=cfg.RANDOM_STATE, n_jobs=-1)
    df = df.assign(iforest_anomaly=iso.fit_predict(z) == -1)
    out["isolation_forest_anomalies"] = int(df["iforest_anomaly"].sum())
    prof = df.groupby("iforest_anomaly")[feats].mean().T.round(2)
    prof.columns = ["normal", "anomaly"]
    out["isolation_forest_profile"] = prof.to_dict(orient="index")

    # (b) Univariate, seasonally aware: deviation of each day's temperature
    # from the city's own 30-day centred rolling mean (robust z-score)
    d = df.sort_values(["location_name", "date"])
    d["temp_robust_z"], roll = _robust_z(d)
    d["temp_anomaly"] = d["temp_robust_z"].abs() > 3.5
    out["temperature_anomalies_robust_z"] = int(d["temp_anomaly"].sum())
    top = d.loc[d["temp_robust_z"].abs().nlargest(8).index,
                ["location_name", "country", "date", "temperature_celsius", "temp_robust_z"]]
    top["date"] = top["date"].dt.date.astype(str)
    out["most_extreme_temperature_anomalies"] = top.round(2).to_dict(orient="records")

    # figure: scatter of anomalies in 2 features + timeline + per-continent rate
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    sample = df.sample(min(30000, len(df)), random_state=cfg.RANDOM_STATE)
    axes[0].scatter(sample.loc[~sample.iforest_anomaly, "temperature_celsius"],
                    sample.loc[~sample.iforest_anomaly, "humidity"], s=2, alpha=0.2, color="#999999", label="normal")
    axes[0].scatter(sample.loc[sample.iforest_anomaly, "temperature_celsius"],
                    sample.loc[sample.iforest_anomaly, "humidity"], s=8, color="#d9534f", label="anomaly")
    axes[0].set(title="Isolation Forest anomalies (sample)", xlabel="Temperature (°C)", ylabel="Humidity (%)")
    axes[0].legend(markerscale=3)
    city = d.groupby("location_name")["temp_anomaly"].sum().idxmax()
    c = d[d.location_name == city]
    axes[1].plot(c.date, c.temperature_celsius, color="#555555", lw=0.8)
    axes[1].plot(c.date, roll.loc[c.index], color="#0275d8", lw=1.5, label="31-day rolling median")
    axes[1].scatter(c.loc[c.temp_anomaly, "date"], c.loc[c.temp_anomaly, "temperature_celsius"],
                    color="#d9534f", zorder=3, label="anomaly (|robust z| > 3.5)")
    axes[1].set(title=f"Temperature anomalies in {city}", ylabel="°C")
    axes[1].legend(fontsize=8)
    axes[1].tick_params(axis="x", rotation=30)
    rate = pd.DataFrame({"Isolation Forest": df.groupby("continent")["iforest_anomaly"].mean(),
                         "Temperature robust z": d.groupby("continent")["temp_anomaly"].mean()}) * 100
    rate.reindex(CONTINENT_ORDER).plot.bar(ax=axes[2], color=["#f0ad4e", "#d9534f"])
    axes[2].set(title="Anomaly rate by continent", ylabel="% of observations", xlabel="")
    axes[2].tick_params(axis="x", rotation=20)
    figs["anomalies"] = save(fig, "20_anomaly_detection")
    out["detector_evaluation_injected"] = evaluate_detectors(df, feats)
    out["anomaly_rate_by_continent_pct"] = rate.round(2).to_dict(orient="index")
    out["city_with_most_temperature_anomalies"] = city
    return {"stats": out, "figures": figs}


# --------------------------------------------------------------------------- climate analysis
def climate(df: pd.DataFrame) -> dict:
    out, figs = {}, {}
    df = df.assign(ym=df["date"].dt.to_period("M").dt.to_timestamp())

    fig, axes = plt.subplots(1, 2, figsize=(16, 4.8))
    m = df.groupby(["ym", "continent"])["temperature_celsius"].mean().unstack()[CONTINENT_ORDER]
    m.plot(ax=axes[0], marker=".", color=[CONTINENT_PALETTE[c] for c in CONTINENT_ORDER])
    axes[0].set(title="Monthly mean temperature by continent", ylabel="°C", xlabel="")

    df["lat_band"] = pd.cut(df["latitude"], bins=[-60, -35, -23.5, 0, 23.5, 35, 50, 70],
                            labels=["35-60°S", "23-35°S", "0-23°S (trop.)", "0-23°N (trop.)",
                                    "23-35°N", "35-50°N", "50-70°N"])
    hm = df.groupby(["lat_band", "month"], observed=True)["temperature_celsius"].mean().unstack()
    sns.heatmap(hm.iloc[::-1], cmap="RdYlBu_r", annot=True, fmt=".0f", ax=axes[1], cbar_kws={"label": "°C"})
    axes[1].set(title="Seasonal cycle by latitude band", xlabel="Month", ylabel="")
    figs["climate_patterns"] = save(fig, "21_climate_patterns")

    # Year-over-year: compare the same calendar months across years
    yo = df.groupby(["continent", "year", "month"])["temperature_celsius"].mean().unstack("year")
    common = yo.dropna()
    yoy = {}
    years = sorted(common.columns)
    for a, b in zip(years[:-1], years[1:]):
        pair = yo[[a, b]].dropna()
        diff = (pair[b] - pair[a]).groupby(level="continent").mean()
        months = sorted(pair.index.get_level_values("month").unique())
        yoy[f"{b} vs {a}"] = {"months_compared": months, "mean_diff_C": diff.round(2).to_dict()}
    out["year_over_year_same_months_raw"] = yoy

    # The local clock time of the observations drifts from afternoon (2024)
    # to early morning (2026), so raw year-on-year differences mix climate with
    # the daily cycle. Hour-adjusted year effects: per continent, OLS of
    # temperature on city + calendar-month fixed effects, a 2-harmonic
    # diurnal term in obs_hour, and year dummies.
    import statsmodels.formula.api as smf
    adj = {}
    for cont, g in df.groupby("continent"):
        g = g.assign(h1s=np.sin(2 * np.pi * g.obs_hour / 24), h1c=np.cos(2 * np.pi * g.obs_hour / 24),
                     h2s=np.sin(4 * np.pi * g.obs_hour / 24), h2c=np.cos(4 * np.pi * g.obs_hour / 24))
        fit = smf.ols("temperature_celsius ~ C(location_name) + C(month) + C(year) + h1s + h1c + h2s + h2c",
                      data=g).fit()
        yr = {int(k.split("T.")[1].rstrip("]")): v for k, v in fit.params.items() if k.startswith("C(year)")}
        raw = smf.ols("temperature_celsius ~ C(location_name) + C(month) + C(year)", data=g).fit()
        yr_raw = {int(k.split("T.")[1].rstrip("]")): v for k, v in raw.params.items() if k.startswith("C(year)")}
        adj[cont] = {f"{y} vs {min(df.year)} (raw)": round(yr_raw[y], 2) for y in sorted(yr_raw)}
        adj[cont].update({f"{y} vs {min(df.year)} (hour-adjusted)": round(yr[y], 2) for y in sorted(yr)})
    out["year_effects_raw_vs_hour_adjusted"] = adj

    hour = df.groupby([df["date"].dt.to_period("M").dt.to_timestamp(), "continent"])["obs_hour"].median().unstack()
    adj_df = pd.DataFrame(adj).T
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
    hour[CONTINENT_ORDER].plot(ax=axes[0], color=[CONTINENT_PALETTE[c] for c in CONTINENT_ORDER])
    axes[0].set(title="Data caveat: local time of observation drifts over the feed's life",
                ylabel="Median local hour of 'last_updated'", xlabel="")
    adj_df.reindex(CONTINENT_ORDER).plot.bar(ax=axes[1], width=0.8,
                                             color=["#f0ad4e", "#d9534f", "#5bc0de", "#0275d8"][:adj_df.shape[1]])
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set(title="Year effect vs 2024 (same city & month): raw vs hour-adjusted", ylabel="°C", xlabel="")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend(fontsize=8)
    figs["yoy_adjusted"] = save(fig, "29_observation_time_drift_and_yoy")

    # Variability: which regions have the largest seasonal swings?
    city = df.groupby(["location_name", "continent"]).agg(
        seasonal_range=("temperature_celsius", lambda s: s.groupby(df.loc[s.index, "month"]).mean().pipe(lambda x: x.max() - x.min())),
        daily_std=("temperature_celsius", "std"), abs_lat=("abs_latitude", "first")).reset_index()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.scatterplot(data=city, x="abs_lat", y="seasonal_range", hue="continent", hue_order=CONTINENT_ORDER,
                    palette=CONTINENT_PALETTE, ax=ax)
    ax.set(title="Seasonal temperature range grows with distance from the equator",
           xlabel="|Latitude|", ylabel="Warmest minus coldest month (°C)")
    figs["seasonal_range"] = save(fig, "22_seasonal_range_vs_latitude")
    out["seasonal_range_by_continent"] = city.groupby("continent")["seasonal_range"].mean().round(1).to_dict()
    out["largest_seasonal_range_cities"] = city.nlargest(5, "seasonal_range").set_index("location_name")["seasonal_range"].round(1).to_dict()
    return {"stats": out, "figures": figs}


# --------------------------------------------------------------------------- environmental impact
def air_quality(df: pd.DataFrame) -> dict:
    out, figs = {}, {}
    aq = list(AQ_SHORT)
    wx = ["temperature_celsius", "humidity", "pressure_mb", "precip_mm", "wind_kph", "cloud",
          "visibility_km", "uv_index"]
    corr = df[aq + wx].corr(method="spearman").loc[aq, wx].rename(index=AQ_SHORT)

    fig, axes = plt.subplots(1, 2, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1.4, 1]})
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=axes[0])
    axes[0].set(title="Spearman correlation: air pollutants vs weather")
    sns.boxplot(data=df, x="continent", y="air_quality_PM2.5", order=CONTINENT_ORDER, hue="continent",
                palette=CONTINENT_PALETTE, ax=axes[1], showfliers=False)
    axes[1].set(title="PM2.5 by continent (outliers hidden)", ylabel="PM2.5 (µg/m³)", xlabel="")
    axes[1].tick_params(axis="x", rotation=20)
    figs["aq_correlation"] = save(fig, "23_air_quality_correlation")

    # Wind disperses pollution: PM2.5 by wind-speed band
    bands = pd.cut(df["wind_kph"], [0, 5, 10, 15, 20, 30, 250])
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    df.groupby(bands, observed=True)["air_quality_PM2.5"].median().plot.bar(ax=axes[0], color="#5bc0de")
    axes[0].set(title="Median PM2.5 by wind speed", xlabel="Wind speed band (kph)", ylabel="µg/m³")
    epa = df["air_quality_us-epa-index"].round().clip(1, 6).map(
        {1: "Good", 2: "Moderate", 3: "Unhealthy (sens.)", 4: "Unhealthy", 5: "Very unhealthy", 6: "Hazardous"})
    share = pd.crosstab(df["continent"], epa, normalize="index").reindex(CONTINENT_ORDER) * 100
    order = [c for c in ["Good", "Moderate", "Unhealthy (sens.)", "Unhealthy", "Very unhealthy", "Hazardous"] if c in share]
    share[order].plot.barh(stacked=True, ax=axes[1], colormap="RdYlGn_r")
    axes[1].set(title="US EPA air-quality category by continent", xlabel="% of observations", ylabel="")
    axes[1].legend(fontsize=7, loc="lower right")
    figs["aq_wind_epa"] = save(fig, "24_air_quality_wind_epa")

    out["spearman_pm25"] = corr.loc["PM2.5"].round(3).to_dict()
    out["spearman_ozone"] = corr.loc["O3"].round(3).to_dict()
    out["median_pm25_by_wind_band"] = {str(k): round(v, 1) for k, v in
                                       df.groupby(bands, observed=True)["air_quality_PM2.5"].median().items()}
    out["median_pm25_by_continent"] = df.groupby("continent")["air_quality_PM2.5"].median().round(1).to_dict()
    out["most_polluted_countries_pm25"] = df.groupby("country")["air_quality_PM2.5"].mean().nlargest(8).round(1).to_dict()
    return {"stats": out, "figures": figs}


# --------------------------------------------------------------------------- feature importance
def feature_importance(df: pd.DataFrame, city_forecast: dict) -> dict:
    """Two questions:
    (1) Which weather / geographic factors explain temperature on a given day?
        -> LightGBM gain, permutation importance, mutual information.
    (2) Which inputs drive the next-day forecasting model?
        -> permutation importance on the test window.
    """
    out, figs = {}, {}
    feats = ["humidity", "pressure_mb", "precip_mm", "wind_kph", "cloud", "visibility_km", "uv_index",
             "latitude", "abs_latitude", "longitude", "day_of_year", "obs_hour",
             "air_quality_Ozone", "air_quality_Nitrogen_dioxide", "air_quality_PM2.5"]
    d = df.sort_values("date")
    cut = d["date"].max() - pd.Timedelta(days=cfg.TEST_DAYS)
    tr, te = d[d.date <= cut], d[d.date > cut]
    model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, random_state=cfg.RANDOM_STATE, verbose=-1)
    model.fit(tr[feats], tr[cfg.TARGET])
    gain = pd.Series(model.booster_.feature_importance("gain"), index=feats)
    perm = permutation_importance(model, te[feats], te[cfg.TARGET], n_repeats=5,
                                  random_state=cfg.RANDOM_STATE, scoring="neg_mean_absolute_error", n_jobs=-1)
    perm = pd.Series(perm.importances_mean, index=feats)
    samp = tr.sample(20000, random_state=cfg.RANDOM_STATE)
    mi = pd.Series(mutual_info_regression(samp[feats], samp[cfg.TARGET], random_state=cfg.RANDOM_STATE), index=feats)
    imp = pd.DataFrame({"LightGBM gain": gain / gain.sum(), "Permutation (ΔMAE)": perm / perm.sum(),
                        "Mutual information": mi / mi.sum()})
    imp = imp.sort_values("Permutation (ΔMAE)", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(17, 5.5))
    imp.plot.barh(ax=axes[0], width=0.8, color=["#5bc0de", "#d9534f", "#f0ad4e"])
    axes[0].invert_yaxis()
    axes[0].set(title="What explains temperature? (normalised importance, 3 methods)", xlabel="share of total")

    m = city_forecast["_fitted"]["LightGBM"]
    te_city, f_city = city_forecast["_test"], city_forecast["_features"]
    p2 = permutation_importance(m, te_city[f_city], te_city[cfg.TARGET], n_repeats=3,
                                random_state=cfg.RANDOM_STATE, scoring="neg_mean_absolute_error", n_jobs=-1)
    p2 = pd.Series(p2.importances_mean, index=f_city).sort_values(ascending=False).head(12)
    p2.plot.barh(ax=axes[1], color="#d9534f")
    axes[1].invert_yaxis()
    axes[1].set(title="Next-day forecaster (LightGBM): permutation importance", xlabel="increase in MAE (°C)")
    figs["feature_importance"] = save(fig, "25_feature_importance")

    out["explain_temperature_test_MAE"] = round(float(np.mean(np.abs(model.predict(te[feats]) - te[cfg.TARGET]))), 3)
    out["explain_temperature_importance"] = imp.round(3).to_dict(orient="index")
    out["forecaster_permutation_importance"] = p2.round(3).to_dict()
    return {"stats": out, "figures": figs}


# --------------------------------------------------------------------------- spatial & geographical
def spatial(df: pd.DataFrame) -> dict:
    out, figs = {}, {}
    city = df.groupby("location_name").agg(
        lat=("latitude", "first"), lon=("longitude", "first"), country=("country", "first"),
        continent=("continent", "first"), temp=("temperature_celsius", "mean"),
        precip=("precip_mm", "mean"), humidity=("humidity", "mean"), pm25=("air_quality_PM2.5", "mean"),
        wind=("wind_kph", "mean"))

    panels = [("temp", "Mean temperature (°C)", "RdYlBu_r"), ("precip", "Mean daily precipitation (mm)", "Blues"),
              ("humidity", "Mean humidity (%)", "YlGnBu"), ("pm25", "Mean PM2.5 (µg/m³)", "YlOrRd")]
    fig, axes = plt.subplots(2, 2, figsize=(18, 8), layout="constrained")
    for ax, (col, title, cmap) in zip(axes.ravel(), panels):
        draw_basemap(ax)
        vmax = city[col].quantile(0.97)
        sc = ax.scatter(city.lon, city.lat, c=city[col], cmap=cmap, s=28, edgecolor="black",
                        linewidth=0.3, vmax=vmax, zorder=2)
        fig.colorbar(sc, ax=ax, shrink=0.7)
        ax.set_title(title)
    fig.suptitle("Spatial patterns across ~200 capital cities", fontsize=14)
    figs["city_maps"] = save(fig, "26_spatial_city_maps")

    # Country choropleth of mean temperature
    country_temp = df.groupby("country")["temperature_celsius"].mean()
    alias = {"United States of America": "United States of America", "USA": "United States of America",
             "Russia": "Russia", "Bosnia and Herzegovina": "Bosnia and Herz.", "Central African Republic": "Central African Rep.",
             "Democratic Republic of Congo": "Dem. Rep. Congo", "Congo": "Congo", "South Sudan": "S. Sudan",
             "Dominican Republic": "Dominican Rep.", "Equatorial Guinea": "Eq. Guinea", "Ivory Coast": "Côte d'Ivoire",
             "Solomon Islands": "Solomon Is.", "Lao People's Democratic Republic": "Laos", "Swaziland": "eSwatini",
             "Czech Republic": "Czechia", "Macedonia": "North Macedonia", "Turkey": "Turkey"}
    cmap = plt.get_cmap("RdYlBu_r")
    norm = plt.Normalize(country_temp.quantile(0.02), country_temp.quantile(0.98))
    lookup = {alias.get(k, k): v for k, v in country_temp.items()}
    fig, ax = plt.subplots(figsize=(16, 7.5))
    draw_basemap(ax, face="#f5f5f5", edge="#cccccc")
    matched = 0
    for props, rings in world_polygons():
        v = lookup.get(props["name"])
        if v is not None:
            matched += 1
            ax.add_collection(PolyCollection(rings, facecolor=cmap(norm(v)), edgecolor="white", linewidth=0.3))
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.6, label="Mean temperature (°C)")
    ax.set_title("Mean temperature by country (capital city), May 2024 – Oct 2026")
    figs["choropleth"] = save(fig, "27_country_temperature_choropleth")
    out["countries_matched_on_map"] = matched

    # Geographical patterns: continent profiles + top/bottom countries
    prof = df.groupby("continent")[["temperature_celsius", "humidity", "precip_mm", "wind_kph", "cloud",
                                    "uv_index", "air_quality_PM2.5"]].mean().reindex(CONTINENT_ORDER)
    z = (prof - prof.mean()) / prof.std()
    fig, axes = plt.subplots(1, 2, figsize=(18, 5.5), gridspec_kw={"width_ratios": [1.2, 1]}, layout="constrained")
    sns.heatmap(z, annot=prof.round(1), fmt="", cmap="RdBu_r", center=0, ax=axes[0],
                cbar_kws={"label": "z-score across continents"})
    axes[0].set(title="Continent weather profile (numbers = mean values)", ylabel="")
    country = df.groupby("country")["temperature_celsius"].mean().sort_values()
    both = pd.concat([country.head(8), country.tail(8)])
    both.plot.barh(ax=axes[1], color=["#0275d8"] * 8 + ["#d9534f"] * 8)
    axes[1].set(title="Coldest and hottest countries (mean °C)", xlabel="°C", ylabel="")
    figs["geo_patterns"] = save(fig, "28_geographical_patterns")

    out["continent_profile"] = prof.round(2).to_dict(orient="index")
    out["hottest_countries"] = country.tail(5).round(1)[::-1].to_dict()
    out["coldest_countries"] = country.head(5).round(1).to_dict()
    out["wettest_countries"] = df.groupby("country")["precip_mm"].mean().nlargest(5).round(2).to_dict()
    out["corr_temp_abs_latitude_city"] = round(float(np.corrcoef(city.temp, city.lat.abs())[0, 1]), 3)
    return {"stats": out, "figures": figs}
