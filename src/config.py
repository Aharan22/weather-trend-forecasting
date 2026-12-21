"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "GlobalWeatherRepository.csv"
CLEAN_CSV = DATA_DIR / "processed" / "weather_clean.csv"
WORLD_GEOJSON = DATA_DIR / "world_countries.geojson"
FIG_DIR = ROOT / "reports" / "figures"
RESULTS_DIR = ROOT / "reports" / "results"

KAGGLE_DATASET = "nelgiriyewithana/global-weather-repository"

RANDOM_STATE = 42
TEST_DAYS = 60          # length of the chronological hold-out window
MIN_OBS_PER_CITY = 200  # cities with fewer daily records are treated as noise

TARGET = "temperature_celsius"

# Imperial duplicates of metric columns; we keep the metric versions only.
IMPERIAL_DUPLICATES = [
    "temperature_fahrenheit", "wind_mph", "pressure_in", "precip_in",
    "feels_like_fahrenheit", "visibility_miles", "gust_mph",
]

WEATHER_COLS = [
    "temperature_celsius", "feels_like_celsius", "humidity", "pressure_mb",
    "precip_mm", "wind_kph", "gust_kph", "cloud", "visibility_km", "uv_index",
]
AIR_QUALITY_COLS = [
    "air_quality_Carbon_Monoxide", "air_quality_Ozone", "air_quality_Nitrogen_dioxide",
    "air_quality_Sulphur_dioxide", "air_quality_PM2.5", "air_quality_PM10",
]

# Physically plausible ranges. Values outside are sensor/feed errors -> NaN.
PHYSICAL_BOUNDS = {
    "temperature_celsius": (-60, 56),
    "feels_like_celsius": (-70, 65),
    "humidity": (0, 100),
    "pressure_mb": (870, 1085),
    "precip_mm": (0, 300),
    "wind_kph": (0, 250),
    "gust_kph": (0, 350),
    "cloud": (0, 100),
    "visibility_km": (0, 50),
    "uv_index": (0, 20),
    "air_quality_Carbon_Monoxide": (0, None),
    "air_quality_Ozone": (0, None),
    "air_quality_Nitrogen_dioxide": (0, None),
    "air_quality_Sulphur_dioxide": (0, None),
    "air_quality_PM2.5": (0, None),
    "air_quality_PM10": (0, None),
}

PM_ACCELERATOR_MISSION = (
    "By making industry-leading tools and education available to individuals from "
    "all backgrounds, we level the playing field for future PM leaders. This is the "
    "PM Accelerator motto, as we grant aspiring and experienced PMs what they need "
    "most - Access. We introduce you to industry leaders, surround you with the right "
    "PM ecosystem, and discover the new world of AI product management skills."
)
