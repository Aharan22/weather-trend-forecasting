# Weather Trend Forecasting: Report

**Aharan Samuel Elankovan** · PM Accelerator Data Science Technical Assessment (Basic + Advanced)

---

> ## PM Accelerator mission
> **"By making industry-leading tools and education available to individuals from all backgrounds, we level the playing field for future PM leaders. This is the PM Accelerator motto, as we grant aspiring and experienced PMs what they need most – Access. We introduce you to industry leaders, surround you with the right PM ecosystem, and discover the new world of AI product management skills."**

---

## Contents
1. [Dataset](#1-dataset)
2. [Data cleaning & preprocessing](#2-data-cleaning--preprocessing)
3. [Exploratory data analysis](#3-exploratory-data-analysis-basic)
4. [Forecasting models](#4-forecasting-basic--advanced)
5. [Anomaly detection](#5-anomaly-detection-advanced)
6. [Climate analysis](#6-climate-analysis-advanced)
7. [Environmental impact: air quality](#7-environmental-impact-air-quality-advanced)
8. [Feature importance](#8-feature-importance-advanced)
9. [Spatial & geographical patterns](#9-spatial--geographical-patterns-advanced)
10. [Conclusions & next steps](#10-conclusions--next-steps)

All numbers below come from `reports/results/results.json`, which `python main.py` regenerates.

---

## 1. Dataset

[Global Weather Repository](https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository) (Kaggle), snapshot downloaded 21 Dec 2026.

| | |
|---|---|
| Rows × columns | 170,928 × 41 |
| Period | 16 May 2024 – 13 Oct 2026 (880 days) |
| Locations | 268 raw names → 204 clean locations in 186 countries |
| Feature groups | temperature, wind, pressure, precipitation, humidity, cloud, visibility, UV, 6 air pollutants + 2 AQ indices, astronomy |

One row is one city's "current weather" captured once a day; `last_updated` is the local timestamp of that capture.

## 2. Data cleaning & preprocessing

| Step | What I did | Effect |
|---|---|---|
| Sparse locations | Dropped place names with < 200 records. Most are one-off noisy rows ("-Kingdom", "Mexico (Grupo Mexico)") | 1,631 rows |
| Mis-geocoded names | Some names map to several places ("Lom" → Bulgaria, Norway and Russia; "Moroni" → Comoros and Utah). I kept only rows at each name's modal position | 464 rows |
| Country names | Same city with translated names ("Polônia", "Турция", "火鸡", "Saudi Arabien"); each location gets its most frequent (English) name | 186 clean countries |
| Duplicates | Duplicate (city, day) records, kept the latest | 384 rows |
| **Feed-glitch day** | On **17 Aug 2026**, ~100 cities jumped > 8 °C from their own 15-day median *on the same day*. That's a collection error, not weather, so I dropped the day | 186 rows |
| Redundant columns | Dropped imperial duplicates (°F, mph, inches, miles) and the epoch column | 41 → 34 base columns |
| Outliers | Physically impossible values → NaN (e.g. wind 2,963 kph, pressure 3,006 mb, temperature 79 °C) and sentinel codes (CO / SO₂ = −9999, PM10 < 0) | 24 values |
| Extreme air quality | Capped each pollutant at its 99.9th percentile | ~170 values per pollutant |
| Missing values | Time interpolation within each city, then city median | 0 missing left |
| Feature engineering | Continent (point-in-polygon on Natural Earth + timezone fallback), month, day of year, \|latitude\|, hemisphere, **local observation hour** | |
| Normalisation | z-score (`StandardScaler`) of numeric features for Isolation Forest and Ridge | |

**Final clean data: 168,725 rows.**

## 3. Exploratory data analysis (Basic)

![Temperature distribution](reports/figures/01_temperature_distribution.png)

Mean temperature across all observations is **21.5 °C**. Africa and Asia are warmest; Europe has the widest spread because of its strong seasons.

![Global trend](reports/figures/02_global_temperature_precipitation_trend.png)

For a fair global series I average a **fixed panel of cities that report on ≥ 95 % of days**, and skip days where < 90 % of the panel reported. Otherwise the global mean jumps whenever the feed drops cities (e.g. on 19 Jan 2026 only 1 city reported, which made the "global mean" 3.9 °C). Most cities are in the Northern Hemisphere, so the global mean peaks in July/August.

![Hemispheres](reports/figures/03_hemisphere_seasonality.png)

The hemispheres have opposite seasons: the north peaks in **July** and the south in **December**.

![Precipitation](reports/figures/04_precipitation_patterns.png)

Rain is reported in **62 % of Oceania observations** (Pacific islands), against 27–39 % elsewhere. South & South-East Asia shows its monsoon peak in June–September.

![Correlation](reports/figures/05_weather_correlation.png)

Correlation with temperature: **UV index +0.48**, **|latitude| −0.55**, **pressure −0.43**, **humidity −0.34**. Feels-like is +0.98, so I leave it out of the models as a near-duplicate of the target.

![Temperature vs latitude](reports/figures/06_temperature_vs_latitude.png)

## 4. Forecasting (Basic + Advanced)

The time axis comes from **`last_updated`**. All models use a **strict chronological split**: the **last 60 days (15 Aug – 13 Oct 2026) are held out** and never seen in training or tuning.
### Choosing the metrics

Forecasting temperature is a **regression** problem: the target is a continuous number. Classification metrics like precision, recall or accuracy don't apply to it. I use:

| Metric | What it tells you | Why it's here |
|---|---|---|
| **MAE** (mean absolute error, °C) | Average size of the miss | Easy to explain ("off by 1.2 °C on average"), so it's the main metric |
| **RMSE** (°C) | Like MAE, but squares the errors first | Penalises big misses more. RMSE ≫ MAE means occasional large errors |
| **MAPE** (%) | Error as a % of the actual value | Skipped when \|actual\| < 1 °C, because dividing by ~0 °C blows up |
| **R²** | Share of the variation explained (1 = perfect) | Can be low even with a small MAE if the test window barely varies |
| **Bias** (°C) | Mean of (forecast − actual) | Shows systematic over- or under-forecasting |
| **Skill vs baseline** (%) | 1 − MAE_model / MAE_baseline | Shows the model is better than a naive guess, not just "small error" |

Precision and recall *do* apply to anomaly detection, a yes/no task. Section 5 measures them there.

**Leakage checks:** time-ordered splits only (no shuffling). Every city-model feature uses data up to the day before, except the observation hour, which is known in advance from the capture schedule. Hyper-parameters and ensemble weights are chosen on a validation window *before* the test window. The test window is used only once, for the final scores.

### 4.1 Global mean temperature, 60-day horizon

| Model | Role | MAE °C | RMSE °C | MAPE % | R² | Bias °C | Skill vs naive |
|---|---|---|---|---|---|---|---|
| Seasonal naive (same day last year) | baseline | 1.411 | 1.518 | 6.41 | −1.67 | +1.38 | 0 % |
| **Harmonic regression** (trend + 3 yearly Fourier pairs) | **basic model** | 0.428 | 0.549 | 1.99 | 0.65 | −0.32 | 70 % |
| Holt-Winters (damped trend, additive yearly seasonality) | advanced | 0.392 | 0.508 | 1.83 | 0.70 | −0.15 | 72 % |
| SARIMAX(1,1,2) + Fourier exogenous terms (order chosen by AIC on train) | advanced | **0.327** | 0.412 | **1.50** | 0.80 | +0.10 | **77 %** |
| **Ensemble** (mean of the three models) | advanced | 0.334 | **0.411** | 1.55 | **0.81** | −0.13 | 76 % |

![Global forecast](reports/figures/10_global_forecast_comparison.png)

- Every model beats the naive baseline by 3–4×. "Same day last year" fails because 2026 runs about 1.5 °C cooler than 2025 in this feed (see §6 for why).
- The ensemble has the **best RMSE and R²** and is within 0.01 °C of the best MAE. Averaging cancels the different errors of the three models (Holt-Winters dips too early in October, harmonic regression drifts low).
- Refit on all data, the ensemble projects the next 30 days (to 12 Nov 2026) falling from ~20.0 to ~17.2 °C as the northern autumn continues:

![Future forecast](reports/figures/11_global_future_forecast.png)

### 4.2 City-level next-day temperature (~200 cities)

A harder, more useful task: predict **tomorrow's temperature in each city**.
Features (all known by the end of day *t−1*): temperature lags 1/2/3/7/14 days, 7- and 30-day rolling means, same day last year, yesterday's humidity, pressure, wind, cloud, rain and UV, latitude and longitude, day-of-year sin/cos, and the **observation hour** (sin/cos, plus yesterday's hour).
Split: train (to 15 Jun 2026, 143k rows) → validation (60 days, used only for LightGBM tuning and ensemble weights) → test (last 60 days, 10.9k rows).

LightGBM tuning (validation MAE): 4 settings of tree size and learning rate scored between 1.345 and 1.353 °C. The best was `num_leaves=63, learning_rate=0.03, min_child_samples=50`. Tuning is worth only ~0.01 °C here, so the features matter much more than the hyper-parameters.

| Model | MAE °C | RMSE °C | MAPE % | R² | Bias °C | Skill vs persistence |
|---|---|---|---|---|---|---|
| Persistence (tomorrow = today) | 1.321 | 1.979 | 8.12 | 0.917 | +0.06 | 0 % |
| Ridge regression (standardised) | 1.305 | 1.821 | 7.79 | 0.930 | −0.26 | 1.2 % |
| Random Forest | 1.217 | 1.772 | 7.50 | 0.934 | +0.02 | 7.9 % |
| **LightGBM (tuned)** | **1.192** | **1.716** | 7.24 | **0.938** | −0.10 | **9.8 %** |
| XGBoost | 1.197 | 1.721 | **7.23** | 0.937 | −0.12 | 9.4 % |
| Ensemble (weights ∝ 1/validation MAE) | 1.197 | 1.724 | 7.27 | 0.937 | −0.11 | 9.4 % |

**Rolling-origin backtest.** One 60-day window could be lucky, so I repeat the whole train-then-test cycle on the three most recent 60-day windows. MAE in °C:

| Test window | Persistence | Ridge | Random Forest | LightGBM | XGBoost | Ensemble (mean) |
|---|---|---|---|---|---|---|
| 15 Aug – 13 Oct 2026 | 1.321 | 1.305 | 1.217 | 1.190 | 1.198 | 1.197 |
| 16 Jun – 14 Aug 2026 | 1.458 | 1.383 | 1.354 | 1.345 | 1.350 | 1.337 |
| 17 Apr – 15 Jun 2026 | 1.597 | 1.493 | 1.472 | 1.437 | 1.441 | 1.438 |
| **Mean ± std** | 1.459 ± 0.14 | 1.394 ± 0.09 | 1.348 ± 0.13 | **1.324 ± 0.13** | 1.330 ± 0.12 | **1.324 ± 0.12** |

The ranking is the same in every window: boosted trees and the ensemble beat Random Forest, which beats Ridge, which beats persistence. Across the three windows, the ensemble ties LightGBM for best average.

![City models](reports/figures/12_city_model_comparison.png)
![City examples](reports/figures/13_city_forecast_examples.png)

- Gradient boosting improves on persistence by **~10 % MAE and ~13 % RMSE** on the final window, and by 9 % MAE on average across the backtest. The gain on RMSE is larger, so the models mostly avoid persistence's big misses on days when the weather turns.
- The ensemble's validation weights are almost equal (0.25 each), because the four models scored within 0.02 °C of each other on validation. So the ensemble roughly matches the best single model rather than beating it. With such similar members, a better ensemble would need more diverse models (e.g. a sequence model), not just reweighting.
- **Easiest cities:** stable tropical climates (Colombo 0.26 °C, Apia 0.30 °C, Majuro, Castries, Port of Spain 0.33 °C). **Hardest:** continental climates with big day-to-day swings (Tokyo 2.8 °C, Bishkek 2.7 °C, Ulaanbaatar 2.6 °C, Astana, Sarajevo).

## 5. Anomaly detection (Advanced)

Two complementary methods:

1. **Isolation Forest** (multivariate, 8 z-scored weather variables, contamination set to 1 %, i.e. it flags the most unusual 1 %): flags **1,683** observations. Compared with normal days, they average **2.0 mm vs 0.1 mm rain**, **26 vs 13 kph wind**, **70 % vs 40 % cloud** and **1,005 vs 1,014 mb pressure**. In other words, it finds **storms**. Oceania (Pacific islands, cyclones) has the highest rate at ~3 %.
2. **Seasonally-aware robust z-score** (univariate): each day's deviation from the city's own 31-day rolling median, scaled by the median absolute deviation (MAD, floored at 1 °C so very stable tropical cities aren't over-flagged); |z| > 3.5 → anomaly. Flags **1,772** temperature anomalies.

![Anomalies](reports/figures/20_anomaly_detection.png)

The city with the most temperature anomalies, **Caracas**, shows **level shifts** between ~18 °C and ~25 °C that last for months. The likely cause is the feed switching between weather stations at different elevations (Caracas sits at ~900 m, next to a coastal plain). So this "anomaly" is a data-source problem, and the method is useful as a **data-quality monitor** as well as for spotting extreme weather. **How good are the detectors? (precision & recall).** The data has no "true anomaly" labels, so I made some: I shifted the temperature on **500 random city-days by ±6 to ±15 °C**, then re-ran both detectors.

| Detector | Recall (injected spikes found) | Precision (flags that were injected) | F1 |
|---|---|---|---|
| Robust z-score | **78.8 %** (57 % for 6–9 °C shifts, 83 % for 9–12 °C, 97 % for 12–15 °C) | 18.3 % | 0.30 |
| Isolation Forest | 2.0 % | 0.6 % | 0.01 |

The precision figures are a lower bound. Of the robust z-score's 2,154 flags, 394 are injected spikes. The rest are about the same number (~1,770) of real anomalies it flagged before any injection, and those count as "false" here only because they have no label. Isolation Forest barely notices a temperature-only spike, because it looks at all 8 variables together. The lesson: **use the robust z-score for single-variable data errors and Isolation Forest for unusual weather combinations (storms)**.

Strong single-day examples: Havana 8.1 °C on 25 Feb 2026 (z = −8.8) and Jerusalem 39 °C on 23 Apr 2025 (z = +8.4, a spring heatwave).

## 6. Climate analysis (Advanced)

![Climate patterns](reports/figures/21_climate_patterns.png)

- **Seasonal range grows with latitude:** the warmest minus coldest month averages **20.7 °C in Europe** and **17.8 °C in Asia**, but only **3.9 °C in Oceania** and ~6 °C in Africa and the Americas. The most continental capitals are **Ulaanbaatar (41 °C)**, Astana (38 °C), Pyongyang (32 °C) and Yerevan (31 °C).
- The latitude-band heatmap shows the tropics (0–23°) staying at 22–27 °C all year, while 50–70 °N swings from −1 °C to 20 °C.

![Seasonal range](reports/figures/22_seasonal_range_vs_latitude.png)

### ⚠️ An important caveat for long-term analysis: observation time drift

Comparing the same months year-on-year, the raw data says Europe and Africa were **~3 °C colder in 2025 and ~6 °C colder in 2026 than in 2024**. That would be implausible as climate. Looking at `last_updated` explains it: **the local clock time of the daily capture drifts steadily**, from mid-afternoon in 2024 (the warmest part of the day) to early morning in 2026 (the coolest) in Africa and Europe.

![Observation drift](reports/figures/29_observation_time_drift_and_yoy.png)

To separate climate from the daily cycle, I fit, per continent, temperature ~ city + calendar month + year + a 2-harmonic function of observation hour. With the hour adjustment, the "cooling" in Africa disappears (−6.0 → +0.9 °C) and in Europe it shrinks (−6.5 → −2.5 °C). The adjustment can't be fully trusted where the hours barely overlap between years (in North and South America, captures moved to ~1–2 am, outside the 2024 range). **Conclusion: this feed can't support claims about long-term warming or cooling** unless the observation time is controlled. I'd flag this to anyone using the dataset for climate trends. It's also why I added the observation hour as a forecasting feature (it ranks in the top 6 for the next-day model, §8).

## 7. Environmental impact: air quality (Advanced)

![AQ correlation](reports/figures/23_air_quality_correlation.png)

Spearman (rank) correlations, which are robust to the heavy right tail of pollution data:

- **PM2.5** is lower when it is **humid (−0.26), cloudy (−0.25), rainy (−0.23)** and **windy (−0.12)**. Rain washes particles out (wet deposition) and wind disperses them.
- **Ozone** rises with **UV (+0.36)** and **temperature (+0.21)** and falls with humidity (−0.41). That fits ozone being formed photochemically in sunlight.

![AQ wind & EPA](reports/figures/24_air_quality_wind_epa.png)

- **Median PM2.5 falls steadily with wind speed**, from 15.6 µg/m³ in calm air (< 5 kph) to 10.2 µg/m³ above 30 kph.
- Asia has the highest median PM2.5 (23.1 µg/m³) and Oceania the lowest (5.6). The countries with the highest mean PM2.5 are Saudi Arabia, China, India, Chile and Kuwait. These are a mix of desert dust (Gulf) and urban/industrial pollution plus winter inversions (Delhi, Beijing, Santiago).

## 8. Feature importance (Advanced)

Two questions, with three different techniques:

**(a) What explains temperature on a given day?** LightGBM trained on non-temperature inputs (weather, air quality, location, day of year, observation hour), evaluated on the hold-out window (MAE 1.73 °C). Importance by **LightGBM gain**, **permutation importance** (increase in test MAE) and **mutual information** (model-free), each normalised to sum to 1.

**(b) What drives the next-day forecaster?** Permutation importance of the LightGBM city model on the test window.

![Feature importance](reports/figures/25_feature_importance.png)

- (a) **|latitude| is the top driver under all three methods**, followed by latitude, pressure and humidity. UV index ranks high by gain but much lower by permutation: gain over-credits features the trees split on often, and UV is largely redundant with latitude and season. Disagreements like this are why it's worth comparing several methods.
- (b) The forecaster is dominated by **yesterday's temperature** (shuffling it adds 3.4 °C to MAE), then the 7- and 30-day rolling means. **Observation hour** (today's and yesterday's) comes next, ahead of latitude, humidity and pressure. That confirms the time-of-day drift found in §6 has predictive value.

## 9. Spatial & geographical patterns (Advanced)

![City maps](reports/figures/26_spatial_city_maps.png)
![Choropleth](reports/figures/27_country_temperature_choropleth.png)

![Geographical patterns](reports/figures/28_geographical_patterns.png)

- City mean temperature vs |latitude|: **r = −0.77**.
- **Hottest capitals:** Doha (Qatar, 33.0 °C), Abu Dhabi (32.5), Phnom Penh (32.1), Muscat (31.8), Kuwait City (31.6). **Coldest:** Iceland (5.3, Reykjavík and Vestmannaeyjar), Ulaanbaatar (6.0), Ottawa (6.6), Oslo (8.4), Andorra la Vella (9.0).
- **Wettest:** Kuala Lumpur, Freetown, Kathmandu, Bandar Seri Begawan and Honiara (monsoon / equatorial rain belts).
- **Continent profiles:** Oceania is the windiest (18 kph), cloudiest (63 %) and cleanest (PM2.5 6.6). North and South America are the most humid (83–84 %). Asia is the most polluted (PM2.5 37.4 mean).
- Note: the USA is represented by "Washington Harbor" (48.1 °N, 123.0 °W, Washington State, not Washington DC), which is why the US shows as cold on the map. That's another geocoding quirk of the feed.

## 10. Conclusions & next steps

**What worked**
- A simple, interpretable seasonal model (harmonic regression) already beats the naive baseline by 3×. Combining it with Holt-Winters and SARIMAX gives the most stable 60-day forecast (MAE 0.33 °C).
- For next-day city forecasts, gradient boosting with lag features beats persistence by ~10 % MAE and ~13 % RMSE, and the ranking holds across a 3-window backtest.

**What I learned about the data**
- The biggest wins came from **data understanding**, not model tuning: the feed-glitch day, mis-geocoded names, station switches (Caracas) and especially the **observation-time drift**. Any long-term climate claim from this dataset must control for observation hour.

**Next steps**
- Use the companion historical archive (e.g. Open-Meteo / ERA5) to get readings at a fixed hour, so climate trends can be compared properly.
- Probabilistic forecasts (quantile LightGBM) to give prediction intervals.
- Sequence models (temporal fusion transformer / N-BEATS) as a more diverse ensemble member.
- A small Streamlit dashboard so non-technical users can pick a city and see its forecast.
