# Weather Trend Forecasting: PM Accelerator Data Science Assessment

**Author:** Aharan Samuel Elankovan · MSc Data Science, UWE Bristol

> ### PM Accelerator mission
> *"By making industry-leading tools and education available to individuals from all backgrounds, we level the playing field for future PM leaders. This is the PM Accelerator motto, as we grant aspiring and experienced PMs what they need most – Access. We introduce you to industry leaders, surround you with the right PM ecosystem, and discover the new world of AI product management skills."*
> — [pmaccelerator.io/about-us](https://www.pmaccelerator.io/about-us)

This project analyses the Kaggle **[Global Weather Repository](https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository)** (daily weather for ~200 capital cities, 41 features, **May 2024 – Oct 2026**, 170,928 rows) and forecasts temperature trends. It covers **both the Basic and the Advanced assessment**.

📄 **The full write-up with every chart is in [`REPORT.md`](REPORT.md).**

## Results at a glance

| Task | Best model | Test MAE | vs. baseline |
|---|---|---|---|
| Global mean temperature, **60-day horizon** | Ensemble (Harmonic regression + Holt-Winters + SARIMAX) | **0.33 °C** (R² 0.81) | Seasonal naive: 1.41 °C |
| City-level temperature, **next day**, ~200 cities | Tuned LightGBM / weighted ensemble of 4 models | **1.19 °C** (R² 0.94; 1.32 °C mean over a 3-window backtest) | Persistence: 1.32 °C (1.46 °C backtest) |

Key findings:
- **Data quality matters more than model choice here.** I found and fixed a feed-wide glitch day (17 Aug 2026, ~100 cities jumped >8 °C at once), place names geocoded to the wrong country (e.g. "Lom" → Bulgaria/Norway/Russia), translated country names, and sentinel values (-9999).
- **The local time of observation drifts** from afternoon (2024) to early morning (2026). Without accounting for this, Europe and Africa look 6 °C "colder" in 2026, which is an artefact, not climate. I add observation hour as a model feature and show raw vs hour-adjusted year effects.
- Latitude is the strongest driver of temperature (r = −0.77 between city mean temperature and |latitude|); pressure, humidity and UV follow.
- **Wind cleans the air:** median PM2.5 falls from 15.6 to 10.2 µg/m³ as wind speed rises; rain, cloud and humidity are also linked to lower PM2.5. Ozone rises with UV and temperature (photochemistry).

## Repository structure

```
├── main.py                    # runs the whole pipeline end-to-end
├── scripts/download_data.py   # downloads the Kaggle CSV (no API key needed)
├── src/
│   ├── config.py              # paths, constants, physical bounds, mission text
│   ├── data_cleaning.py       # cleaning, outlier handling, imputation, normalisation
│   ├── eda.py                 # basic EDA + global daily series
│   ├── forecasting.py         # global (60-day) and city-level (next-day) models + ensembles
│   ├── advanced.py            # anomalies, climate, air quality, feature importance, spatial
│   └── plotting.py            # shared style + world basemap
├── data/world_countries.geojson   # Natural Earth country outlines (public domain) for maps
├── reports/figures/           # all generated charts (PNG)
├── reports/results/results.json   # every metric and statistic quoted in the report
├── REPORT.md                  # the report
└── requirements.txt
```

## How to run

Python 3.10+ (tested on 3.13).

```bash
git clone <this repo> && cd weather-trend-forecasting
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_data.py   # saves data/GlobalWeatherRepository.csv (~45 MB)
python main.py                    # ~2 minutes on a laptop
```

Outputs: `reports/figures/*.png`, `reports/results/results.json` and `data/processed/weather_clean.csv`.

The dataset is updated daily on Kaggle, so re-running later will give slightly different numbers. The report uses the snapshot downloaded on 21 Dec 2026 (last observation 13 Oct 2026).

## Methodology (short version)

1. **Cleaning:** dropped sparse/noisy locations (<200 records), mis-geocoded rows, duplicate city-days and one feed-glitch day; harmonised country names; removed imperial duplicate columns; physically impossible values and sentinel codes → NaN; air-quality readings capped at the 99.9th percentile; time-based interpolation within each city; z-score normalisation for modelling and anomaly detection.
2. **EDA:** distributions, global and hemisphere trends, precipitation patterns, correlation matrix, temperature vs latitude.
3. **Forecasting (uses `last_updated`):** strict chronological split, last 60 days held out.
   - Global series: seasonal naive → harmonic regression (basic) → Holt-Winters, SARIMAX + Fourier (AIC-selected) → mean ensemble.
   - City panel: persistence → Ridge, Random Forest, LightGBM (tuned on a validation window), XGBoost on lag/rolling/calendar/observation-hour features → ensemble weighted by validation MAE; plus a 3-window rolling-origin backtest.
   - Metrics: MAE, RMSE, MAPE, R², bias and skill vs a naive baseline (regression metrics; see REPORT §4 for why not precision/recall).
4. **Advanced:** Isolation Forest + seasonally-aware robust z-score anomalies, evaluated with precision/recall on 500 injected synthetic anomalies; climate patterns by continent and latitude band; air quality vs weather (Spearman); feature importance by LightGBM gain, permutation importance and mutual information; maps and continent/country comparisons.

## Demo video

▶️ *Link to the 1–2 minute demo video: (to be added)*

## Tools

Python, pandas, scikit-learn, statsmodels, LightGBM, XGBoost, matplotlib/seaborn. I used an AI coding assistant to help write and review parts of the code and documentation.
