"""Run the full Weather Trend Forecasting pipeline.

    python scripts/download_data.py   # once, fetches the Kaggle CSV
    python main.py                    # cleaning -> EDA -> forecasting -> advanced analyses

Figures are written to reports/figures/, numeric results to reports/results/results.json.
"""
from __future__ import annotations

import json
import time

import numpy as np

from src import advanced, config as C, eda, forecasting
from src.data_cleaning import clean, load_raw


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


def main() -> None:
    t0 = time.time()
    step = lambda msg: print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)  # noqa: E731

    if not C.RAW_CSV.exists():
        raise SystemExit("Dataset missing: run `python scripts/download_data.py` first.")

    step("Loading and cleaning data")
    df, clean_log = clean(load_raw())
    C.CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.CLEAN_CSV, index=False)

    results = {"mission": C.PM_ACCELERATOR_MISSION, "cleaning": clean_log}
    step("Basic EDA")
    results["eda"] = eda.run(df)
    step("Forecasting: global series (60-day horizon)")
    results["forecast_global"] = forecasting.forecast_global(eda.daily_global_series(df))
    step("Forecasting: city-level next-day models + ensemble")
    city_fc = forecasting.forecast_cities(df)
    results["forecast_city"] = city_fc
    step("Advanced: anomaly detection")
    results["anomalies"] = advanced.anomalies(df)
    step("Advanced: climate analysis")
    results["climate"] = advanced.climate(df)
    step("Advanced: air quality")
    results["air_quality"] = advanced.air_quality(df)
    step("Advanced: feature importance")
    results["feature_importance"] = advanced.feature_importance(df, city_fc)
    step("Advanced: spatial & geographical patterns")
    results["spatial"] = advanced.spatial(df)

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = C.RESULTS_DIR / "results.json"
    out.write_text(json.dumps(_jsonable(results), indent=2, default=str))
    step(f"Done. Results -> {out.relative_to(C.ROOT)}, figures -> {C.FIG_DIR.relative_to(C.ROOT)}/")


if __name__ == "__main__":
    main()
