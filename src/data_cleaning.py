"""Data cleaning & preprocessing.

Steps (each one is logged so the report can quote exact numbers):
1. Parse timestamps and build a daily ``date`` key.
2. Harmonise location/country names (the feed contains a few rows with
   translated or misspelled country names, e.g. "Polônia", "Турция") and
   drop rows where one city name was geocoded to a different place.
3. Drop locations with too few observations (one-off noisy rows).
4. Remove duplicate (location, date) records and "feed-glitch" days on
   which most cities jump at once.
5. Drop imperial duplicates of metric columns.
6. Outliers: replace physically impossible values and sentinel codes
   (e.g. -9999) with NaN, then cap extreme air-quality readings at the
   99.9th percentile.
7. Missing values: time-based interpolation within each city, then
   city-median fill for anything left.
8. Add helper columns (continent, month, day-of-year, ...).
9. Normalisation: a z-scored copy of the numeric features for modelling
   and anomaly detection (``normalize``).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from sklearn.preprocessing import StandardScaler

from . import config as C

TZ_TO_CONTINENT = {
    "Europe": "Europe", "Asia": "Asia", "Africa": "Africa", "Australia": "Oceania",
    "Pacific": "Oceania", "Indian": "Africa", "Atlantic": "Europe",
}


def load_raw(path=C.RAW_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


def _continent_lookup(lat: pd.Series, lon: pd.Series, tz: pd.Series) -> pd.Series:
    """Point-in-polygon against Natural Earth countries; timezone fallback."""
    gj = json.loads(C.WORLD_GEOJSON.read_text())
    out = pd.Series(index=lat.index, dtype=object)
    pts = np.column_stack([lon.values, lat.values])
    for feat in gj["features"]:
        geom = feat["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for poly in polys:
            inside = MplPath(np.asarray(poly[0])).contains_points(pts)
            out[inside & out.isna().values] = feat["properties"]["continent"]
    # Small islands are missing from the low-res map: fall back to the timezone.
    region = tz.str.split("/").str[0]
    americas = np.where(lat >= 12.5, "North America", "South America")
    fallback = region.map(TZ_TO_CONTINENT).where(region != "America", americas)
    out = out.fillna(fallback)
    return out.replace({"Seven seas (open ocean)": "Oceania"})


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log: dict = {"raw_rows": len(df), "raw_cols": df.shape[1]}
    df = df.copy()

    # 1. timestamps
    df["last_updated"] = pd.to_datetime(df["last_updated"])
    df["date"] = df["last_updated"].dt.normalize()

    # 2/3. names: keep locations with a stable daily history, and give each
    # location its most frequent (English) country name.
    counts = df["location_name"].value_counts()
    keep = counts[counts >= C.MIN_OBS_PER_CITY].index
    log["locations_raw"] = int(df["location_name"].nunique())
    log["rows_dropped_sparse_locations"] = int((~df["location_name"].isin(keep)).sum())
    df = df[df["location_name"].isin(keep)]
    # a few names are shared by different places (e.g. "Lom" is geocoded to
    # Bulgaria, Norway and Russia): keep only rows at the location's modal position
    pos = df["latitude"].round(0).astype(str) + "," + df["longitude"].round(0).astype(str)
    modal_pos = pos.groupby(df["location_name"]).transform(lambda s: s.mode().iloc[0])
    log["rows_dropped_ambiguous_geocoding"] = int((pos != modal_pos).sum())
    df = df[pos == modal_pos]
    main_country = df.groupby("location_name")["country"].agg(lambda s: s.value_counts().index[0])
    df["country"] = df["location_name"].map(main_country)
    # coordinates also drift slightly between feed versions; use the modal pair
    for col in ["latitude", "longitude", "timezone"]:
        df[col] = df["location_name"].map(df.groupby("location_name")[col].agg(lambda s: s.mode().iloc[0]))
    log["locations_kept"] = int(df["location_name"].nunique())
    log["countries_kept"] = int(df["country"].nunique())

    # 4. duplicates
    before = len(df)
    df = df.sort_values("last_updated").drop_duplicates(["location_name", "date"], keep="last")
    log["duplicate_rows_dropped"] = before - len(df)

    # 4b. feed-glitch days: days on which a large share of cities jump far away
    # from their own recent level at the same time (a data-collection problem,
    # not weather). Those whole days are dropped.
    piv = df.pivot_table(index="date", columns="location_name", values=C.TARGET)
    dev = (piv - piv.rolling(15, center=True, min_periods=5).median()).abs()
    share = (dev > 8).sum(axis=1) / piv.notna().sum(axis=1)
    glitch_days = share[share > 0.25].index
    log["feed_glitch_days_dropped"] = [str(d.date()) for d in glitch_days]
    log["feed_glitch_rows_dropped"] = int(df["date"].isin(glitch_days).sum())
    df = df[~df["date"].isin(glitch_days)]

    # 5. redundant unit columns
    df = df.drop(columns=C.IMPERIAL_DUPLICATES + ["last_updated_epoch"])

    # 6. outliers -> NaN (physical bounds and sentinel codes)
    invalid = {}
    for col, (lo, hi) in C.PHYSICAL_BOUNDS.items():
        bad = pd.Series(False, index=df.index)
        if lo is not None:
            bad |= df[col] < lo
        if hi is not None:
            bad |= df[col] > hi
        invalid[col] = int(bad.sum())
        df.loc[bad, col] = np.nan
    log["invalid_values_set_to_nan"] = {k: v for k, v in invalid.items() if v}

    capped = {}
    for col in C.AIR_QUALITY_COLS:
        cap = df[col].quantile(0.999)
        capped[col] = int((df[col] > cap).sum())
        df[col] = df[col].clip(upper=cap)
    log["air_quality_values_capped_p99_9"] = capped

    # 7. missing values: interpolate in time within each city
    num_cols = C.WEATHER_COLS + C.AIR_QUALITY_COLS
    log["missing_before_impute"] = int(df[num_cols].isna().sum().sum())
    df = df.sort_values(["location_name", "date"])
    df[num_cols] = (
        df.set_index("date").groupby("location_name")[num_cols]
        .transform(lambda s: s.interpolate(method="time", limit_direction="both"))
        .values
    )
    df[num_cols] = df[num_cols].fillna(df.groupby("location_name")[num_cols].transform("median"))
    log["missing_after_impute"] = int(df[num_cols].isna().sum().sum())

    # 8. helper columns
    df["continent"] = _continent_lookup(df["latitude"], df["longitude"], df["timezone"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.dayofyear
    df["abs_latitude"] = df["latitude"].abs()
    # local clock time of the observation: it drifts over the life of the feed,
    # which matters for any comparison across time (see climate analysis)
    df["obs_hour"] = df["last_updated"].dt.hour + df["last_updated"].dt.minute / 60
    df["hemisphere"] = np.where(df["latitude"] >= 0, "Northern", "Southern")

    log["clean_rows"] = len(df)
    log["clean_cols"] = df.shape[1]
    log["date_min"] = str(df["date"].min().date())
    log["date_max"] = str(df["date"].max().date())
    log["n_days"] = int(df["date"].nunique())
    return df.reset_index(drop=True), log


def normalize(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, StandardScaler]:
    """Return a z-scored copy of ``cols`` (mean 0, std 1)."""
    scaler = StandardScaler()
    z = pd.DataFrame(scaler.fit_transform(df[cols]), columns=cols, index=df.index)
    return z, scaler
