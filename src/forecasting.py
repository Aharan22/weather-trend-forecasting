"""Forecasting models.

Two forecasting tasks, both evaluated on the last ``TEST_DAYS`` days
(a strict chronological hold-out, nothing from the test window is seen in
training):

A. Global series, 60-day horizon (basic + advanced)
   Target: daily global mean temperature, built from ``last_updated``.
   Models: seasonal naive (baseline), harmonic regression (basic model),
   Holt-Winters, SARIMAX with Fourier terms, and an ensemble.

B. City-level, next-day horizon (advanced)
   Target: tomorrow's temperature in each of ~200 cities.
   Models: persistence (baseline), Ridge, Random Forest, LightGBM, XGBoost,
   and a validation-weighted ensemble.
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

from . import config as C
from .plotting import save

warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------- metrics
def metrics(y_true, y_pred, baseline_pred=None) -> dict:
    """Regression metrics. ``baseline_pred`` adds a skill score:
    the % reduction in MAE compared with the naive baseline (0 % = no better
    than the baseline, 100 % = perfect)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    nz = np.abs(y_true) > 1.0  # MAPE is unstable near 0 °C
    mae = mean_absolute_error(y_true, y_pred)
    out = {
        "MAE": round(float(mae), 3),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "MAPE_%": round(float(np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100), 2),
        "R2": round(float(r2_score(y_true, y_pred)), 3),
        "Bias": round(float(np.mean(y_pred - y_true)), 3),
    }
    if baseline_pred is not None:
        base = mean_absolute_error(y_true, np.asarray(baseline_pred, float))
        out["Skill_vs_baseline_%"] = round(float((1 - mae / base) * 100), 1)
    return out


# --------------------------------------------------------------------------- A. global series
def fourier_terms(index: pd.DatetimeIndex, K: int = 3, period: float = 365.25) -> pd.DataFrame:
    t = (index - pd.Timestamp("2024-01-01")).days.values
    cols = {}
    for k in range(1, K + 1):
        cols[f"sin_{k}"] = np.sin(2 * np.pi * k * t / period)
        cols[f"cos_{k}"] = np.cos(2 * np.pi * k * t / period)
    out = pd.DataFrame(cols, index=index)
    out["trend"] = t / 365.25
    return out


def _select_sarimax(y: pd.Series, exog: pd.DataFrame):
    best = None
    for order in [(1, 1, 1), (2, 1, 1), (1, 1, 2), (2, 1, 2)]:
        fit = SARIMAX(y, exog=exog, order=order).fit(disp=False)
        if best is None or fit.aic < best[1].aic:
            best = (order, fit)
    return best


def forecast_global(series: pd.Series) -> dict:
    train, test = series.iloc[:-C.TEST_DAYS], series.iloc[-C.TEST_DAYS:]
    preds = {}

    # Baseline: same day last year
    preds["Seasonal naive (last year)"] = series.shift(365).loc[test.index].values

    # Basic model: harmonic (Fourier) regression with linear trend
    Xtr, Xte = fourier_terms(train.index), fourier_terms(test.index)
    lr = LinearRegression().fit(Xtr, train)
    preds["Harmonic regression"] = lr.predict(Xte)

    # Holt-Winters with additive yearly seasonality
    hw = ExponentialSmoothing(train, trend="add", damped_trend=True, seasonal="add",
                              seasonal_periods=365).fit()
    preds["Holt-Winters"] = hw.forecast(len(test)).values

    # SARIMAX: Fourier seasonality as exogenous regressors + ARIMA errors.
    # The level drifts slowly, so we difference once (d=1) and choose (p, q)
    # by AIC on the training data only.
    sx_order, sx = _select_sarimax(train, Xtr.drop(columns="trend"))
    preds["SARIMAX + Fourier"] = sx.forecast(len(test), exog=Xte.drop(columns="trend")).values

    ens_members = ["Harmonic regression", "Holt-Winters", "SARIMAX + Fourier"]
    preds["Ensemble (mean)"] = np.mean([preds[m] for m in ens_members], axis=0)

    base = preds["Seasonal naive (last year)"]
    scores = {name: metrics(test.values, p, base) for name, p in preds.items()}

    # Plot
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(train.index[-240:], train.iloc[-240:], color="black", lw=1, label="Train (last 240 days)")
    ax.plot(test.index, test, color="black", lw=2.5, label="Actual (test)")
    styles = {"Seasonal naive (last year)": ":", "Harmonic regression": "--",
              "Holt-Winters": "--", "SARIMAX + Fourier": "--", "Ensemble (mean)": "-"}
    for name, p in preds.items():
        ax.plot(test.index, p, ls=styles[name], lw=2 if "Ensemble" in name else 1.3, label=name)
    ax.axvline(test.index[0], color="grey", ls=":")
    ax.set(title=f"Global mean temperature: {C.TEST_DAYS}-day forecast vs actual", ylabel="°C")
    ax.legend(ncol=3, fontsize=9)
    fig_path = save(fig, "10_global_forecast_comparison")

    # Future forecast beyond the data with models refit on everything
    horizon = 30
    future_idx = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    Xall, Xf = fourier_terms(series.index), fourier_terms(future_idx)
    f_lr = LinearRegression().fit(Xall, series).predict(Xf)
    f_hw = ExponentialSmoothing(series, trend="add", damped_trend=True, seasonal="add",
                                seasonal_periods=365).fit().forecast(horizon).values
    f_sx = SARIMAX(series, exog=Xall.drop(columns="trend"), order=sx_order).fit(disp=False).forecast(
        horizon, exog=Xf.drop(columns="trend")).values
    future = pd.Series(np.mean([f_lr, f_hw, f_sx], axis=0), index=future_idx)
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.plot(series.index[-180:], series.iloc[-180:], color="black", lw=1.2, label="Observed")
    ax.plot(future.index, future, color="#d9534f", lw=2.5, label="Ensemble forecast (next 30 days)")
    ax.set(title="Global mean temperature: forecast beyond the last observation", ylabel="°C")
    ax.legend()
    fut_path = save(fig, "11_global_future_forecast")

    return {
        "train_days": len(train), "test_days": len(test), "sarimax_order": list(sx_order),
        "test_start": str(test.index[0].date()), "test_end": str(test.index[-1].date()),
        "scores": scores, "figures": {"comparison": fig_path, "future": fut_path},
        "future_forecast": {str(k.date()): round(float(v), 2) for k, v in future.items()},
    }


# --------------------------------------------------------------------------- B. city-level panel
LAG_FEATURES = ["humidity", "pressure_mb", "wind_kph", "cloud", "precip_mm", "uv_index"]


def build_panel(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (city, day). Features only use information up to day t-1."""
    d = df[["location_name", "date", "latitude", "longitude", "abs_latitude", "obs_hour", C.TARGET] + LAG_FEATURES]
    d = d.sort_values(["location_name", "date"]).copy()
    g = d.groupby("location_name")
    for lag in [1, 2, 3, 7, 14]:
        d[f"temp_lag{lag}"] = g[C.TARGET].shift(lag)
    shifted = g[C.TARGET].shift(1)
    d["temp_roll7"] = shifted.groupby(d["location_name"]).transform(lambda s: s.rolling(7, min_periods=3).mean())
    d["temp_roll30"] = shifted.groupby(d["location_name"]).transform(lambda s: s.rolling(30, min_periods=10).mean())
    # same calendar day one year earlier (matched on date, not row position)
    ly = d[["location_name", "date", C.TARGET]].rename(columns={C.TARGET: "temp_last_year"})
    ly["date"] = ly["date"] + pd.Timedelta(days=365)
    d = d.merge(ly, on=["location_name", "date"], how="left")
    g = d.groupby("location_name")
    for col in LAG_FEATURES:
        d[f"{col}_lag1"] = g[col].shift(1)
    # Gaps between records: a lag is only valid if the previous record is yesterday
    d["days_since_prev"] = g["date"].diff().dt.days
    doy = d["date"].dt.dayofyear
    # the observation time of day is known in advance (scrape schedule) and
    # drives a large part of the day-to-day variation (diurnal cycle)
    d["hour_sin"], d["hour_cos"] = np.sin(2 * np.pi * d["obs_hour"] / 24), np.cos(2 * np.pi * d["obs_hour"] / 24)
    d["obs_hour_lag1"] = g["obs_hour"].shift(1)
    d = d.drop(columns="obs_hour")
    d["doy_sin"], d["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    d = d.drop(columns=LAG_FEATURES)
    d = d[d["days_since_prev"] <= 3]
    # last-year temperature is missing for the first year: fill with 30-day mean
    d["temp_last_year"] = d["temp_last_year"].fillna(d["temp_roll30"])
    return d.dropna().reset_index(drop=True)


def forecast_cities(df: pd.DataFrame) -> dict:
    panel = build_panel(df)
    features = [c for c in panel.columns if c not in ("location_name", "date", C.TARGET)]
    last = panel["date"].max()
    test_start = last - pd.Timedelta(days=C.TEST_DAYS - 1)
    val_start = test_start - pd.Timedelta(days=C.TEST_DAYS)
    tr = panel[panel.date < val_start]
    va = panel[(panel.date >= val_start) & (panel.date < test_start)]
    te = panel[panel.date >= test_start]

    # Small hyper-parameter search for LightGBM, scored on the validation
    # window only (the test window is never used for any choice).
    grid = [dict(num_leaves=31, learning_rate=0.05, min_child_samples=20),
            dict(num_leaves=63, learning_rate=0.05, min_child_samples=20),
            dict(num_leaves=63, learning_rate=0.03, min_child_samples=50),
            dict(num_leaves=127, learning_rate=0.03, min_child_samples=50)]
    tuning = []
    for params in grid:
        m = lgb.LGBMRegressor(n_estimators=800, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              random_state=C.RANDOM_STATE, verbose=-1, **params)
        m.fit(tr[features], tr[C.TARGET])
        tuning.append({**params, "val_MAE": round(float(mean_absolute_error(va[C.TARGET], m.predict(va[features]))), 4)})
    best_lgb = min(tuning, key=lambda r: r["val_MAE"])
    best_lgb_params = {k: v for k, v in best_lgb.items() if k != "val_MAE"}

    def make_models():
        return {
            "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "Random Forest": RandomForestRegressor(n_estimators=150, max_depth=18, min_samples_leaf=5,
                                                   max_samples=0.5, n_jobs=-1, random_state=C.RANDOM_STATE),
            "LightGBM": lgb.LGBMRegressor(n_estimators=800, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                          random_state=C.RANDOM_STATE, verbose=-1, **best_lgb_params),
            "XGBoost": XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=7, subsample=0.8,
                                    colsample_bytree=0.8, random_state=C.RANDOM_STATE, n_jobs=-1),
        }

    # Step 1: fit on train, score on validation -> ensemble weights
    val_mae = {}
    for name, m in make_models().items():
        m.fit(tr[features], tr[C.TARGET])
        val_mae[name] = mean_absolute_error(va[C.TARGET], m.predict(va[features]))
    inv = {k: 1 / v for k, v in val_mae.items()}
    weights = {k: v / sum(inv.values()) for k, v in inv.items()}

    # Step 2: refit on train+validation, score on the untouched test window
    trva = pd.concat([tr, va])
    preds = {"Persistence (yesterday)": te["temp_lag1"].values}
    fitted = {}
    for name, m in make_models().items():
        m.fit(trva[features], trva[C.TARGET])
        fitted[name] = m
        preds[name] = m.predict(te[features])
    preds["Ensemble (weighted)"] = sum(weights[k] * preds[k] for k in weights)
    scores = {name: metrics(te[C.TARGET], p, preds["Persistence (yesterday)"]) for name, p in preds.items()}

    # Plot: model comparison bar chart
    sc = pd.DataFrame(scores).T
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.5), layout="constrained")
    colors = ["#999999"] + ["#5bc0de"] * 4 + ["#d9534f"]
    sc["MAE"].plot.barh(ax=axes[0], color=colors)
    axes[0].set(title="Next-day city temperature: MAE on test window (lower is better)", xlabel="°C")
    sc["RMSE"].plot.barh(ax=axes[1], color=colors)
    axes[1].set(title="RMSE on test window", xlabel="°C")
    for ax in axes:
        ax.invert_yaxis()
        ax.bar_label(ax.containers[0], fmt="%.3f", fontsize=9, padding=2)
    axes[1].set_yticklabels([])
    bar_path = save(fig, "12_city_model_comparison")

    # Plot: example cities, actual vs ensemble
    te = te.assign(ensemble=preds["Ensemble (weighted)"])
    examples = [c for c in ["London", "Tokyo", "Nairobi", "Buenos Aires"] if c in set(te.location_name)]
    fig, axes = plt.subplots(len(examples), 1, figsize=(14, 2.6 * len(examples)), sharex=True)
    for ax, city in zip(np.atleast_1d(axes), examples):
        c = te[te.location_name == city]
        ax.plot(c.date, c[C.TARGET], color="black", lw=2, label="Actual")
        ax.plot(c.date, c["ensemble"], color="#d9534f", lw=1.6, ls="--", label="Ensemble forecast")
        ax.set_title(f"{city}: next-day forecast on the test window", fontsize=11)
        ax.set_ylabel("°C")
    np.atleast_1d(axes)[0].legend()
    city_path = save(fig, "13_city_forecast_examples")

    # Rolling-origin backtest: repeat the whole fit/test cycle on three
    # consecutive 60-day windows, so the scores don't depend on one window.
    folds = []
    for k in range(3):
        f_end = last - pd.Timedelta(days=k * C.TEST_DAYS)
        f_start = f_end - pd.Timedelta(days=C.TEST_DAYS - 1)
        f_tr = panel[panel.date < f_start]
        f_te = panel[(panel.date >= f_start) & (panel.date <= f_end)]
        row = {"window": f"{f_start.date()} to {f_end.date()}",
               "Persistence (yesterday)": mean_absolute_error(f_te[C.TARGET], f_te["temp_lag1"])}
        fold_preds = []
        for name, m in make_models().items():
            m.fit(f_tr[features], f_tr[C.TARGET])
            p = m.predict(f_te[features])
            fold_preds.append(p)
            row[name] = mean_absolute_error(f_te[C.TARGET], p)
        row["Ensemble (mean)"] = mean_absolute_error(f_te[C.TARGET], np.mean(fold_preds, axis=0))
        folds.append(row)
    bt = pd.DataFrame(folds).set_index("window")
    backtest = {"MAE_by_window": bt.round(3).to_dict(orient="index"),
                "MAE_mean": bt.mean().round(3).to_dict(), "MAE_std": bt.std().round(3).to_dict()}

    per_city = te.assign(abs_err=(te[C.TARGET] - te["ensemble"]).abs()).groupby("location_name")["abs_err"].mean()

    return {
        "n_rows": {"train": len(tr), "validation": len(va), "test": len(te)},
        "test_start": str(test_start.date()), "test_end": str(last.date()),
        "features": features,
        "validation_MAE": {k: round(v, 3) for k, v in val_mae.items()},
        "ensemble_weights": {k: round(v, 3) for k, v in weights.items()},
        "lightgbm_tuning": tuning, "lightgbm_chosen": best_lgb_params,
        "backtest": backtest,
        "scores": scores,
        "best_cities_MAE": per_city.nsmallest(5).round(2).to_dict(),
        "worst_cities_MAE": per_city.nlargest(5).round(2).to_dict(),
        "figures": {"comparison": bar_path, "examples": city_path},
        "_fitted": fitted, "_test": te, "_features": features,
    }
